#!/usr/bin/env python3
"""Train a video diffusion model using the Reward Flow pipeline.

Runs the full reward flow training loop: loads a pretrained diffusion model,
injects LoRA adapters, and optimizes them using face identity preservation
reward signals.

Usage:
    python scripts/train.py --config config/default.yaml
    python scripts/train.py --config config/default.yaml --max-steps 100
    python scripts/train.py --help
"""

import argparse
import logging
import os
import sys
from pathlib import Path

import torch
import yaml

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.training.config import (
    CheckpointConfig,
    DataConfig,
    ModelConfig,
    OptimizerConfig,
    RewardFLConfig,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)


def load_config(config_path: str, overrides: dict) -> RewardFLConfig:
    """Load pipeline configuration from a YAML file with CLI overrides.

    Args:
        config_path: Path to the YAML configuration file.
        overrides: Dictionary of CLI argument overrides.

    Returns:
        Populated RewardFLConfig dataclass.
    """
    with open(config_path, "r") as f:
        raw = yaml.safe_load(f)

    # Build nested config
    model_cfg = ModelConfig(**raw.get("model", {}))
    optimizer_cfg = OptimizerConfig(**raw.get("optimizer", {}))
    data_cfg = DataConfig(**raw.get("data", {}))
    ckpt_cfg = CheckpointConfig(**raw.get("checkpoint", {}))

    config = RewardFLConfig(
        exp_name=raw.get("exp_name", "reward_fl_training"),
        seed=raw.get("seed", 42),
        output_dir=raw.get("output_dir", "./output"),
        max_steps=raw.get("max_steps", 200),
        train_batch_size=raw.get("train_batch_size", 8),
        max_grad_norm=raw.get("max_grad_norm", 1.0),
        logging_steps=raw.get("logging_steps", 1),
        model=model_cfg,
        optimizer=optimizer_cfg,
        data=data_cfg,
        checkpoint=ckpt_cfg,
    )

    # Apply CLI overrides
    if overrides.get("max_steps") is not None:
        config.max_steps = overrides["max_steps"]
    if overrides.get("learning_rate") is not None:
        config.optimizer.learning_rate = overrides["learning_rate"]
    if overrides.get("batch_size") is not None:
        config.train_batch_size = overrides["batch_size"]

    return config


def main() -> None:
    """Main entry point for reward flow training."""
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--config",
        type=str,
        default="config/default.yaml",
        help="Path to YAML configuration file.",
    )
    parser.add_argument(
        "--max-steps",
        type=int,
        default=None,
        help="Override maximum training steps.",
    )
    parser.add_argument(
        "--learning-rate",
        type=float,
        default=None,
        help="Override learning rate.",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=None,
        help="Override global batch size.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Override random seed.",
    )
    args = parser.parse_args()

    # Load configuration
    overrides = {
        "max_steps": args.max_steps,
        "learning_rate": args.learning_rate,
        "batch_size": args.batch_size,
    }
    config = load_config(args.config, overrides)
    if args.seed is not None:
        config.seed = args.seed

    config.validate()

    # Set random seed
    torch.manual_seed(config.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(config.seed)

    logger.info("Experiment: %s", config.exp_name)
    logger.info("Output directory: %s", config.output_dir)
    logger.info("Max steps: %d", config.max_steps)
    os.makedirs(config.output_dir, exist_ok=True)

    # Initialize model
    logger.info("Loading diffusion model and reward scorer...")
    from src.models.diffusion_module import WanTrainingModule

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = WanTrainingModule(
        model_paths=config.model.model_paths,
        reward_model_path=config.model.reward_model_path,
        tokenizer_path=config.model.tokenizer_path,
        trainable_models=config.model.trainable_models,
        lora_base_model=config.model.lora_base_model,
        lora_target_modules=config.model.lora_target_modules,
        lora_rank=config.model.lora_rank,
        use_gradient_checkpointing=config.model.use_gradient_checkpointing,
        use_gradient_checkpointing_offload=config.model.use_gradient_checkpointing_offload,
        extra_inputs=config.model.extra_inputs,
        num_inference_steps=config.model.num_inference_steps,
        mid_timestep=config.model.mid_timestep,
        final_timestep=config.model.final_timestep,
        max_timestep_boundary=config.model.max_timestep_boundary,
        min_timestep_boundary=config.model.min_timestep_boundary,
        device=device,
    )

    # Initialize dataset
    logger.info("Loading training dataset...")
    from src.data.dataset import DataConfig as DatasetDataConfig
    from src.data.dataset import create_dataloader

    data_cfg = DatasetDataConfig(
        metadata_path=config.data.metadata_path,
        video_max_pixels=config.data.video_max_pixels,
        repeat=config.data.repeat,
    )
    dataloader = create_dataloader(data_cfg, batch_size=config.train_batch_size)

    # Initialize optimizer
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(
        trainable_params,
        lr=config.optimizer.learning_rate,
    )

    # Run training
    logger.info("Starting reward flow training...")
    from src.training.trainer import RewardFLTrainer

    trainer = RewardFLTrainer(
        config=config,
        model=model,
        dataloader=dataloader,
        optimizer=optimizer,
        device=device,
    )
    final_metrics = trainer.train()

    logger.info("Training complete. Final metrics: %s", final_metrics)


if __name__ == "__main__":
    main()
