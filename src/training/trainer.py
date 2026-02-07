"""Training loop and pipeline orchestration for reward flow diffusion training.

Implements the main training loop that coordinates:
1. Data loading and batching
2. Forward pass through the diffusion model
3. Reward scoring and loss computation
4. LoRA parameter optimization via DeepSpeed
5. Metrics logging and checkpointing
"""

import logging
import os
import time
from typing import Any, Dict, Optional

import numpy as np
import torch
import torchvision.transforms.functional as TF
from tqdm import tqdm

from src.training.config import RewardFLConfig

logger = logging.getLogger(__name__)


class RewardFLTrainer:
    """Trainer for the Reward Flow Diffusion Pipeline.

    Manages the training loop, handling data iteration, model forward/backward
    passes, optimizer steps, metric tracking, and checkpoint saving.

    Args:
        config: Pipeline configuration.
        model: The WAN training module.
        dataloader: Training data loader.
        optimizer: PyTorch optimizer (or DeepSpeed engine).
        device: Training device.
    """

    def __init__(
        self,
        config: RewardFLConfig,
        model: torch.nn.Module,
        dataloader: torch.utils.data.DataLoader,
        optimizer: Optional[Any] = None,
        device: str = "cuda",
    ) -> None:
        self.config = config
        self.model = model
        self.dataloader = dataloader
        self.optimizer = optimizer
        self.device = device
        self.global_step = 0
        self.metrics_history: list = []

    def train(self) -> Dict[str, float]:
        """Run the training loop.

        Iterates through the dataset for the configured number of epochs,
        performing forward passes, backward passes, and optimizer steps at
        each training step. Logs metrics and saves checkpoints at configured
        intervals.

        Returns:
            Final training metrics dictionary.
        """
        logger.info(
            "Starting training: max_steps=%d, batch_size=%d, lr=%.2e",
            self.config.max_steps,
            self.config.train_batch_size,
            self.config.optimizer.learning_rate,
        )

        for epoch in range(self.config.optimizer.num_train_epochs):
            logger.info("Epoch %d starting...", epoch)
            epoch_metrics = self._train_epoch(epoch)

            if self.global_step >= self.config.max_steps:
                break

        logger.info("Training complete at step %d.", self.global_step)
        return epoch_metrics

    def _train_epoch(self, epoch: int) -> Dict[str, float]:
        """Run one training epoch.

        Args:
            epoch: Current epoch number.

        Returns:
            Aggregated metrics for the epoch.
        """
        epoch_losses, epoch_face_scores, epoch_kl_losses = [], [], []

        for batch_dict in tqdm(self.dataloader, desc=f"Epoch {epoch}"):
            if self.global_step >= self.config.max_steps:
                break

            step_start = time.time()
            metrics = self._train_step(batch_dict)
            step_time = time.time() - step_start

            metrics["time/step"] = step_time
            epoch_losses.append(metrics.get("actor/loss", 0.0))
            epoch_face_scores.append(metrics.get("actor/face_score", 0.0))
            epoch_kl_losses.append(metrics.get("actor/kl_loss", 0.0))

            if self.global_step % self.config.logging_steps == 0:
                logger.info(
                    "Step %d | loss=%.4f | face_score=%.4f | kl_loss=%.4f | time=%.2fs",
                    self.global_step,
                    metrics.get("actor/loss", 0.0),
                    metrics.get("actor/face_score", 0.0),
                    metrics.get("actor/kl_loss", 0.0),
                    step_time,
                )

            self.metrics_history.append(metrics)

            # Checkpointing
            if (
                self.config.checkpoint.save_steps > 0
                and self.global_step > 0
                and self.global_step % self.config.checkpoint.save_steps == 0
            ):
                self._save_checkpoint()

            self.global_step += 1

        return {
            "epoch": epoch,
            "loss/mean": float(np.mean(epoch_losses)) if epoch_losses else 0.0,
            "face_score/mean": float(np.mean(epoch_face_scores)) if epoch_face_scores else 0.0,
            "kl_loss/mean": float(np.mean(epoch_kl_losses)) if epoch_kl_losses else 0.0,
        }

    def _train_step(self, batch_dict: Dict[str, Any]) -> Dict[str, float]:
        """Execute a single training step.

        Converts the batch to the expected format, runs the model forward pass,
        computes loss, and performs the optimizer step.

        Args:
            batch_dict: Batched data with 'video' tensor and 'prompt' array.

        Returns:
            Step metrics dictionary.
        """
        # Convert batch to model-expected format
        prompt = batch_dict["prompt"][0]
        video_frames = batch_dict["video"][0]  # (T, C, H, W)
        video_pil = [TF.to_pil_image(v) for v in torch.unbind(video_frames, dim=0)]
        data = {"prompt": prompt, "video": video_pil}

        # Forward pass
        loss, face_score, kl_loss = self.model(data)

        # Backward pass
        if self.optimizer is not None:
            self.optimizer.zero_grad()
            loss.backward()
            if self.config.max_grad_norm > 0:
                torch.nn.utils.clip_grad_norm_(
                    self.model.parameters(),
                    self.config.max_grad_norm,
                )
            self.optimizer.step()
        else:
            # DeepSpeed handles backward and step internally
            loss.backward()

        metrics = {
            "actor/loss": loss.float().detach().cpu().item(),
            "actor/face_score": face_score.float().detach().cpu().item(),
            "actor/kl_loss": (kl_loss.float().detach().cpu().item()
                             if isinstance(kl_loss, torch.Tensor) else float(kl_loss)),
        }
        return metrics

    def _save_checkpoint(self) -> None:
        """Save a model checkpoint at the current training step."""
        ckpt_dir = os.path.join(
            self.config.checkpoint.output_dir,
            f"checkpoint-{self.global_step}",
        )
        os.makedirs(ckpt_dir, exist_ok=True)

        # Save trainable parameters only (LoRA weights)
        trainable_state = {
            k: v.cpu() for k, v in self.model.state_dict().items()
            if (hasattr(v, "requires_grad") and v.requires_grad)
        }
        torch.save(trainable_state, os.path.join(ckpt_dir, "diffusion_module.pth"))
        logger.info("Checkpoint saved to %s", ckpt_dir)
