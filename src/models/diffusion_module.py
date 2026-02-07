"""WAN video diffusion training module with reward flow optimization.

Implements the core training module that:
1. Loads the WAN video diffusion pipeline components
2. Injects LoRA adapters into the specified DiT component
3. Runs the reward flow denoising process with gradient truncation
4. Computes face identity preservation scores as reward signals
5. Produces a combined loss (reward + KL divergence) for optimization
"""

import gc
import json
import logging
import os
import queue
import types
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from typing import Dict, List, Optional, Tuple

import imageio
import numpy as np
import torch
from einops import reduce
from torchvision.io import write_video

from src.models.euler_scheduler import EulerScheduler
from src.models.lora import add_lora_to_model
from src.reward.face_analysis import Face, FaceAnalysis

logger = logging.getLogger(__name__)


def vae_output_to_video_tensor(
    vae_output: torch.Tensor,
    pattern: str = "B C T H W",
    min_value: float = -1,
    max_value: float = 1,
) -> torch.Tensor:
    """Convert VAE decoder output to a displayable video tensor.

    Args:
        vae_output: Raw VAE output tensor.
        pattern: Dimension pattern of the input tensor.
        min_value: Minimum value in the input range.
        max_value: Maximum value in the input range.

    Returns:
        Video tensor with pixel values in [0, 255], shape (T, H, W, C).
    """
    if pattern != "T H W C":
        vae_output = reduce(vae_output, f"{pattern} -> T H W C", reduction="mean")
    video_tensor = ((vae_output - min_value) * (255 / (max_value - min_value))).clip(0, 255)
    return video_tensor


def _training_loss(self, **inputs) -> Tuple[torch.Tensor, torch.Tensor]:
    """Reward flow training loss with truncated gradient computation.

    Runs the full denoising trajectory, computing gradients only for timesteps
    >= mid_timestep. For gradient-enabled steps, also computes a KL divergence
    loss between the LoRA-adapted and base model predictions.

    Returns:
        Tuple of (decoded_video, kl_loss).
    """
    self.scheduler.set_timesteps(num_inference_steps=self.num_inference_steps)
    inputs["latents"] = self.generate_noise(inputs["latents"].shape, seed=24, rand_device=self.device)

    timesteps = self.scheduler.timesteps
    models = {name: getattr(self, name) for name in self.in_iteration_models}
    kl_loss_total = 0
    kl_steps = 0

    for i, timestep in enumerate(timesteps):
        current_timestep = timestep.expand([1])
        current_sigma = current_timestep / self.scheduler.num_train_timesteps

        # Switch DiT model based on timestep threshold
        if timestep.item() < 0.9 * self.scheduler.num_train_timesteps and self.dit2 is not None and models["dit"] is not self.dit2:
            models["dit"] = self.dit2
        elif timestep.item() >= 0.9 * self.scheduler.num_train_timesteps and self.dit is not None and models["dit"] is not self.dit:
            models["dit"] = self.dit

        timestep = timestep.unsqueeze(0).to(dtype=torch.float32, device=self.device)
        inputs["timestep"] = timestep

        # Gradient truncation: only compute gradients for later timesteps
        if i < self.mid_timestep:
            inputs["less_mid_step"] = True
            with torch.no_grad():
                model_pred = self.model_fn(**models, **inputs)
        else:
            inputs["less_mid_step"] = False
            model_pred = self.model_fn(**models, **inputs)

            # KL loss: compare LoRA-adapted vs base predictions
            with torch.no_grad():
                inputs["less_mid_step"] = True
                models["dit"].disable_adapter_layers()
                model_pred_no_lora = self.model_fn(**models, **inputs)
            models["dit"].enable_adapter_layers()
            kl_loss_step = torch.mean(
                (model_pred.float() - model_pred_no_lora.float()) ** 2
                / (2 * current_sigma.float() ** 2)
            )
            kl_loss_total += kl_loss_step
            kl_steps += 1

        # Euler denoising step
        if i < self.final_timestep:
            inputs["latents"] = self.scheduler.step(model_pred, timestep, inputs["latents"]).to(torch.bfloat16)
        else:
            inputs["latents"] = self.scheduler.step(model_pred, timestep, inputs["latents"]).to(torch.bfloat16)
            break

        if "first_frame_latents" in inputs:
            inputs["latents"][:, :, 0:1] = inputs["first_frame_latents"]

    kl_loss = kl_loss_total / kl_steps if kl_steps > 0 else torch.tensor(0.0)
    video_decoded = self.vae.decode(inputs["latents"], device=self.device, tiled=True)
    return video_decoded, kl_loss


class WanTrainingModule(torch.nn.Module):
    """Training module for WAN video diffusion models with reward flow optimization.

    Orchestrates the complete reward flow training forward pass:
    1. Encodes text prompts and preprocesses input video
    2. Extracts face embeddings from input video as reference
    3. Runs the denoising process with gradient truncation
    4. Decodes generated latents to video frames
    5. Scores generated faces against reference embeddings
    6. Computes combined loss = -reward_signal + KL_divergence

    Args:
        model_paths: Path to JSON file listing diffusion model component paths.
        reward_model_path: Path to directory containing face analysis ONNX models.
        tokenizer_path: Path to the text tokenizer (UMT5-XXL).
        trainable_models: Comma-separated model component names to train.
        lora_base_model: Model component to apply LoRA to (e.g., "dit2").
        lora_target_modules: Comma-separated LoRA target module names.
        lora_rank: LoRA decomposition rank.
        use_gradient_checkpointing: Enable gradient checkpointing for memory savings.
        use_gradient_checkpointing_offload: Offload checkpointed activations to CPU.
        extra_inputs: Comma-separated extra input types.
        num_inference_steps: Number of Euler denoising steps.
        mid_timestep: Gradient-enabled boundary (steps before this are frozen).
        final_timestep: Last denoising step index.
        max_timestep_boundary: Upper timestep boundary for noise schedule.
        min_timestep_boundary: Lower timestep boundary for noise schedule.
    """

    def __init__(
        self,
        model_paths: str,
        reward_model_path: str,
        tokenizer_path: str,
        trainable_models: Optional[str] = None,
        lora_base_model: Optional[str] = None,
        lora_target_modules: str = "q,k,v,o,ffn.0,ffn.2",
        lora_rank: int = 32,
        use_gradient_checkpointing: bool = True,
        use_gradient_checkpointing_offload: bool = False,
        extra_inputs: Optional[str] = None,
        num_inference_steps: int = 8,
        mid_timestep: int = 4,
        final_timestep: int = 7,
        max_timestep_boundary: float = 1.0,
        min_timestep_boundary: float = 0.9,
        device: str = "cuda",
        **kwargs,
    ) -> None:
        super().__init__()

        try:
            from diffsynth.pipelines.wan_video_new import WanVideoPipeline
            from diffsynth.utils import ModelConfig
        except ImportError:
            raise ImportError(
                "diffsynth is required. Install the DiffSynth-Studio package."
            )

        # Load model configs from JSON
        model_configs = []
        if model_paths is not None:
            with open(model_paths, "r", encoding="utf-8") as f:
                paths = json.load(f)
            model_configs += [ModelConfig(path=path) for path in paths]

        self.pipe = WanVideoPipeline.from_pretrained(
            torch_dtype=torch.bfloat16,
            device="cpu",
            model_configs=model_configs,
            tokenizer_config=ModelConfig(path=tokenizer_path),
            redirect_common_files=False,
        )

        # Apply custom scheduler and training patches
        self.pipe.scheduler = EulerScheduler(
            num_train_timesteps=1000, shift=5, device=device,
        )
        self.pipe.training_loss = types.MethodType(_training_loss, self.pipe)
        self.pipe.scheduler.set_timesteps(1000)

        # Load face analysis reward model
        self.face_model = FaceAnalysis(root=reward_model_path, device=device)

        # Freeze non-trainable components
        trainable_list = [] if trainable_models is None else trainable_models.split(",")
        self.pipe.freeze_except(trainable_list)

        # Apply LoRA to specified model component
        if lora_base_model is not None:
            model = add_lora_to_model(
                getattr(self.pipe, lora_base_model),
                target_modules=lora_target_modules.split(","),
                lora_rank=lora_rank,
            )
            setattr(self.pipe, lora_base_model, model)

        # Store configuration
        self.use_gradient_checkpointing = use_gradient_checkpointing
        self.use_gradient_checkpointing_offload = use_gradient_checkpointing_offload
        self.extra_inputs = extra_inputs.split(",") if extra_inputs else []
        self.max_timestep_boundary = max_timestep_boundary
        self.min_timestep_boundary = min_timestep_boundary
        self.pipe.num_inference_steps = num_inference_steps
        self.pipe.mid_timestep = mid_timestep
        self.pipe.final_timestep = final_timestep
        self.device = device

        # Background video saving
        self.io_executor = ThreadPoolExecutor(max_workers=1)
        self.io_queue: queue.Queue = queue.Queue()
        self.output_path = "./output_video/"
        self.global_step = 0

    def forward(self, data: Dict) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Run the complete reward flow forward pass.

        Args:
            data: Dictionary with 'prompt' (str) and 'video' (list of PIL images).

        Returns:
            Tuple of (total_loss, face_score, kl_loss) tensors.
        """
        inputs = self._preprocess(data)
        face_embeddings = inputs["face_embeddings"].to(
            device=self.pipe.device, dtype=self.pipe.torch_dtype,
        )

        # Step 1: Denoising + VAE decode
        video_decoded, kl_loss = self.pipe.training_loss(**inputs)

        # Step 2: Convert to video tensor for visualization
        video_tensor = vae_output_to_video_tensor(video_decoded)
        self._submit_video_save(video_tensor, self.output_path)

        # Step 3: Extract face embeddings from generated video
        video_decoded = video_decoded[0].permute(1, 0, 2, 3)  # (C, T, H, W) -> (T, C, H, W)
        video_decoded = torch.clamp(video_decoded, min=-1, max=1)

        self.face_model.detection_model.torch_model.to(self.pipe.device)
        self.face_model.arcface_model.torch_model.to(self.pipe.device)

        id_embeds, id_masked = [], []
        face_num = 0
        for f in video_decoded:
            f = f.float()
            bboxes, kpss = self.face_model.detection_model.detect(f)
            if bboxes.shape[0] > 0:
                indexed_bboxes = [(i, x) for i, x in enumerate(bboxes)]
                sorted_bboxes = sorted(
                    indexed_bboxes,
                    key=lambda item: (item[1][2] - item[1][0]) * (item[1][3] - item[1][1]),
                )
                max_index, _ = sorted_bboxes[-1]
                kps = kpss[max_index]
                face = Face(bbox=bboxes[max_index][0:4], kps=kps, det_score=bboxes[max_index][4])
                id_embeds.append(self.face_model.arcface_model.get(f, face))
                id_masked.append(1)
                face_num += 1
            else:
                id_embeds.append(torch.zeros(512).to(self.pipe.device))
                id_masked.append(0)

        assert face_num > 0, "No faces detected in generated video"

        id_embeds = torch.stack(id_embeds).unsqueeze(0)
        id_masked = torch.tensor(id_masked).unsqueeze(0).to(self.pipe.device)

        # Step 4: Compute face similarity reward
        face_score = self.face_model.pool_embedding_loss(
            id_embeds, face_embeddings, id_masked,
        ).to(self.pipe.device)

        del video_tensor, video_decoded
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        # Step 5: Compute total loss
        # Reward signal: higher face_score = better identity preservation
        # Normalize and negate to create a minimizable loss
        loss = -(face_score.bfloat16() - 0.54) / 0.16 * 0.1
        loss += kl_loss
        loss = loss.to(self.pipe.device)

        self.global_step += 1

        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        return loss, face_score, kl_loss

    def _preprocess(self, data: Dict) -> Dict:
        """Preprocess input data for the diffusion pipeline.

        Encodes text prompts, preprocesses video frames, and extracts
        reference face embeddings from the input video.

        Args:
            data: Dictionary with 'prompt' and 'video' keys.

        Returns:
            Processed inputs dictionary for the training loss function.
        """
        inputs_posi = {"prompt": data["prompt"]}
        inputs_nega = {}

        inputs_shared = {
            "input_video": data["video"],
            "height": data["video"][0].size[1],
            "width": data["video"][0].size[0],
            "num_frames": len(data["video"]),
            "face_model": self.face_model,
            "cfg_scale": 1,
            "tiled": False,
            "rand_device": self.pipe.device,
            "use_gradient_checkpointing": self.use_gradient_checkpointing,
            "use_gradient_checkpointing_offload": self.use_gradient_checkpointing_offload,
            "cfg_merge": False,
            "vace_scale": 1,
            "max_timestep_boundary": self.max_timestep_boundary,
            "min_timestep_boundary": self.min_timestep_boundary,
        }

        for extra_input in self.extra_inputs:
            if extra_input == "input_image":
                inputs_shared["input_image"] = data["video"][0]
            elif extra_input == "end_image":
                inputs_shared["end_image"] = data["video"][-1]
            else:
                inputs_shared[extra_input] = data.get(extra_input)

        for unit in self.pipe.units:
            inputs_shared, inputs_posi, inputs_nega = self.pipe.unit_runner(
                unit, self.pipe, inputs_shared, inputs_posi, inputs_nega,
            )
        return {**inputs_shared, **inputs_posi}

    def _submit_video_save(self, video_tensor: torch.Tensor, output_path: str) -> None:
        """Submit a video save operation to the background thread pool."""
        rank = int(os.environ.get("RANK", 0))
        if rank != 0:
            return

        # Drain completed futures
        while not self.io_queue.empty():
            try:
                future = self.io_queue.get_nowait()
                if not future.done():
                    self.io_queue.put(future)
                    return
            except queue.Empty:
                break

        step = self.global_step
        video_data = video_tensor.clone().detach().cpu().float().numpy()
        video_data = video_data.round().astype(np.uint8)

        future = self.io_executor.submit(
            self._save_video, video_data, output_path, rank, step,
        )
        self.io_queue.put(future)

    @staticmethod
    def _save_video(
        video_data: np.ndarray,
        output_path: str,
        rank: int,
        step: int,
    ) -> None:
        """Save video frames to disk in a background thread."""
        timestamp = datetime.now().strftime("%Y%m%d%H%M%S")
        save_dir = os.path.join(output_path, "decode_videos")
        os.makedirs(save_dir, exist_ok=True)
        filename = f"video_rank{rank}_iter{step}_time{timestamp}.mp4"
        filepath = os.path.join(save_dir, filename)

        if video_data.shape[0] == 1:
            imageio.imwrite(filepath.replace(".mp4", ".png"), video_data[0])
        else:
            video_tensor = torch.from_numpy(video_data)
            write_video(filepath, video_tensor, fps=16, video_codec="libx264")
