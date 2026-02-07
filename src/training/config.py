"""Configuration dataclass for the Reward Flow Diffusion Pipeline.

Defines the hierarchical configuration structure for the entire training
pipeline, including model, optimizer, data, and distributed training settings.
"""

import logging
from dataclasses import dataclass, field
from typing import Optional

logger = logging.getLogger(__name__)


@dataclass
class ModelConfig:
    """Configuration for the diffusion model and LoRA adapters.

    Args:
        model_paths: Path to JSON file listing model component paths.
        tokenizer_path: Path to the text tokenizer directory.
        reward_model_path: Path to face analysis ONNX model directory.
        lora_base_model: Which model component to apply LoRA to.
        lora_target_modules: Comma-separated LoRA target module names.
        lora_rank: LoRA decomposition rank.
        num_inference_steps: Number of Euler denoising steps.
        mid_timestep: Gradient-enabled boundary step index.
        final_timestep: Last denoising step index.
        max_timestep_boundary: Upper timestep boundary.
        min_timestep_boundary: Lower timestep boundary.
        trainable_models: Comma-separated model components to train.
        use_gradient_checkpointing: Enable gradient checkpointing.
        use_gradient_checkpointing_offload: Offload checkpointed activations to CPU.
        extra_inputs: Comma-separated extra input types.
    """

    model_paths: Optional[str] = None
    tokenizer_path: Optional[str] = None
    reward_model_path: Optional[str] = None
    lora_base_model: str = "dit2"
    lora_target_modules: str = "q,k,v,o,ffn.0,ffn.2"
    lora_rank: int = 32
    num_inference_steps: int = 8
    mid_timestep: int = 4
    final_timestep: int = 7
    max_timestep_boundary: float = 1.0
    min_timestep_boundary: float = 0.9
    trainable_models: str = "dit2"
    use_gradient_checkpointing: bool = True
    use_gradient_checkpointing_offload: bool = True
    extra_inputs: str = "input_image"


@dataclass
class OptimizerConfig:
    """Configuration for the optimizer and learning rate scheduler.

    Args:
        learning_rate: Peak learning rate.
        lr_scheduler_type: Scheduler type (constant, cosine, linear).
        warmup_steps: Number of warmup steps.
        num_train_epochs: Number of training epochs.
        per_device_train_batch_size: Micro-batch size per GPU.
        gradient_accumulation_steps: Steps to accumulate before optimizer update.
    """

    learning_rate: float = 2.5e-6
    lr_scheduler_type: str = "constant"
    warmup_steps: int = 10
    num_train_epochs: int = 1
    per_device_train_batch_size: int = 1
    gradient_accumulation_steps: int = 1


@dataclass
class DataConfig:
    """Configuration for the training dataset.

    Args:
        metadata_path: Path to the video dataset metadata CSV.
        video_max_pixels: Maximum pixel count per frame.
        repeat: Dataset repetition factor.
    """

    metadata_path: Optional[str] = None
    video_max_pixels: int = 230400
    repeat: int = 100


@dataclass
class CheckpointConfig:
    """Configuration for checkpointing.

    Args:
        save_steps: Save checkpoint every N steps.
        output_dir: Directory to save checkpoints.
        max_to_keep: Maximum number of checkpoints to retain.
    """

    save_steps: int = 25
    output_dir: str = "./output/checkpoints"
    max_to_keep: int = 5


@dataclass
class RewardFLConfig:
    """Top-level configuration for the Reward Flow Diffusion Pipeline.

    Args:
        exp_name: Experiment name for logging.
        seed: Random seed for reproducibility.
        output_dir: Base output directory.
        max_steps: Maximum training steps.
        train_batch_size: Global batch size.
        max_grad_norm: Maximum gradient norm for clipping.
        logging_steps: Log metrics every N steps.
        model: Model configuration.
        optimizer: Optimizer configuration.
        data: Data configuration.
        checkpoint: Checkpoint configuration.
    """

    exp_name: str = "reward_fl_training"
    seed: int = 42
    output_dir: str = "./output"
    max_steps: int = 200
    train_batch_size: int = 8
    max_grad_norm: float = 1.0
    logging_steps: int = 1

    model: ModelConfig = field(default_factory=ModelConfig)
    optimizer: OptimizerConfig = field(default_factory=OptimizerConfig)
    data: DataConfig = field(default_factory=DataConfig)
    checkpoint: CheckpointConfig = field(default_factory=CheckpointConfig)

    def validate(self) -> None:
        """Validate that required configuration fields are set.

        Raises:
            ValueError: If required paths are not configured.
        """
        if self.model.model_paths is None:
            raise ValueError("model.model_paths is required")
        if self.model.tokenizer_path is None:
            raise ValueError("model.tokenizer_path is required")
        if self.model.reward_model_path is None:
            raise ValueError("model.reward_model_path is required")
        if self.data.metadata_path is None:
            raise ValueError("data.metadata_path is required")
        if self.max_steps <= 0:
            raise ValueError("max_steps must be > 0")
        logger.info("Configuration validated successfully.")
