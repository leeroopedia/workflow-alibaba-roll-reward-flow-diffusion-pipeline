#!/usr/bin/env python3
"""Merge sharded SafeTensors model files into a single checkpoint.

After distributed training, model weights may be split across multiple shard
files. This script consolidates them into a single SafeTensors file for
simpler deployment.

Usage:
    python scripts/merge_shards.py \\
        --shard-dir /path/to/shards/ \\
        --output-path /path/to/merged_model.safetensors \\
        --num-shards 6
"""

import argparse
import logging
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


def main() -> None:
    """Merge sharded model files into a single checkpoint."""
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--shard-dir",
        type=str,
        required=True,
        help="Directory containing sharded SafeTensors files.",
    )
    parser.add_argument(
        "--output-path",
        type=str,
        required=True,
        help="Path to save the merged model.",
    )
    parser.add_argument(
        "--num-shards",
        type=int,
        default=6,
        help="Number of shard files to merge (default: 6).",
    )
    parser.add_argument(
        "--dtype",
        type=str,
        default="bfloat16",
        choices=["float32", "float16", "bfloat16"],
        help="Output data type (default: bfloat16).",
    )
    args = parser.parse_args()

    dtype_map = {
        "float32": torch.float32,
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
    }
    target_dtype = dtype_map[args.dtype]

    shard_dir = Path(args.shard_dir)
    shard_files = [
        f"diffusion_pytorch_model-{i+1:05d}-of-{args.num_shards:05d}.safetensors"
        for i in range(args.num_shards)
    ]

    full_state_dict = {}
    for shard_file in shard_files:
        shard_path = shard_dir / shard_file
        if not shard_path.exists():
            logger.warning("Shard not found: %s, skipping.", shard_path)
            continue
        logger.info("Loading %s...", shard_file)
        with safe_open(str(shard_path), framework="pt", device="cpu") as f:
            for key in f.keys():
                full_state_dict[key] = f.get_tensor(key).to(dtype=target_dtype)

    logger.info(
        "Merged %d parameters from %d shards.",
        len(full_state_dict),
        args.num_shards,
    )

    output_path = Path(args.output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    save_file(full_state_dict, str(output_path))
    logger.info("Saved merged model to %s", output_path)


if __name__ == "__main__":
    main()
