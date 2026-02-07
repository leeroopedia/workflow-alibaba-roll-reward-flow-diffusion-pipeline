#!/usr/bin/env python3
"""Merge trained LoRA adapter weights into the base diffusion model.

After training, LoRA adapters are saved as separate checkpoint files. This
script merges them back into the base model weights to produce a single
deployable model that can be used for inference without LoRA overhead.

Usage:
    python scripts/merge_lora.py \\
        --lora-path /path/to/lora_checkpoint.safetensors \\
        --base-model-path /path/to/base_model.safetensors \\
        --output-path /path/to/merged_model.safetensors \\
        --alpha 1.0
"""

import argparse
import logging
import sys
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.models.lora import merge_lora_into_state_dict

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


def load_state_dict_from_safetensors(
    file_path: str,
    device: str = "cpu",
) -> dict:
    """Load a state dict from a SafeTensors file.

    Args:
        file_path: Path to the SafeTensors file.
        device: Device to load tensors to.

    Returns:
        State dictionary mapping parameter names to tensors.
    """
    state_dict = {}
    with safe_open(file_path, framework="pt", device=device) as f:
        for k in f.keys():
            state_dict[k] = f.get_tensor(k)
    return state_dict


def main() -> None:
    """Merge LoRA weights into base model and save."""
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--lora-path",
        type=str,
        required=True,
        help="Path to LoRA adapter weights (SafeTensors format).",
    )
    parser.add_argument(
        "--base-model-path",
        type=str,
        required=True,
        help="Path to the base model weights (SafeTensors format).",
    )
    parser.add_argument(
        "--output-path",
        type=str,
        required=True,
        help="Path to save the merged model (SafeTensors format).",
    )
    parser.add_argument(
        "--alpha",
        type=float,
        default=1.0,
        help="LoRA merge scaling factor (default: 1.0).",
    )
    args = parser.parse_args()

    logger.info("Loading base model from %s...", args.base_model_path)
    base_sd = load_state_dict_from_safetensors(args.base_model_path)

    logger.info("Loading LoRA adapter from %s...", args.lora_path)
    lora_sd = load_state_dict_from_safetensors(args.lora_path)

    # Clean LoRA key prefixes
    clean_lora_sd = {}
    for k, v in lora_sd.items():
        clean_k = k.replace("base_model.model.", "")
        clean_lora_sd[clean_k] = v

    logger.info("Merging with alpha=%.2f...", args.alpha)
    merged_sd = merge_lora_into_state_dict(
        base_state_dict=base_sd,
        lora_state_dict=clean_lora_sd,
        alpha=args.alpha,
        device="cpu",
        dtype=torch.bfloat16,
    )

    output_dir = Path(args.output_path).parent
    output_dir.mkdir(parents=True, exist_ok=True)
    save_file(merged_sd, args.output_path)
    logger.info("Merged model saved to %s", args.output_path)


if __name__ == "__main__":
    main()
