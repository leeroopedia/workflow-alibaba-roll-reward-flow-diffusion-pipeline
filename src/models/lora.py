"""LoRA (Low-Rank Adaptation) utilities for diffusion model fine-tuning.

Provides functions for injecting LoRA adapters into model components and
merging trained LoRA weights back into base model weights.
"""

import logging
from typing import Dict, List, Optional

import torch
from peft import LoraConfig, get_peft_model

logger = logging.getLogger(__name__)


def add_lora_to_model(
    model: torch.nn.Module,
    target_modules: List[str],
    lora_rank: int,
    lora_alpha: Optional[int] = None,
) -> torch.nn.Module:
    """Inject LoRA adapters into a model's target modules.

    Wraps the specified modules with low-rank adapter layers for
    parameter-efficient fine-tuning.

    Args:
        model: The base model to add LoRA adapters to.
        target_modules: List of module names to apply LoRA to
            (e.g., ["q", "k", "v", "o", "ffn.0", "ffn.2"]).
        lora_rank: Rank of the low-rank decomposition.
        lora_alpha: LoRA scaling factor. Defaults to lora_rank.

    Returns:
        Model wrapped with LoRA adapters.
    """
    if lora_alpha is None:
        lora_alpha = lora_rank
    lora_config = LoraConfig(
        r=lora_rank,
        lora_alpha=lora_alpha,
        target_modules=target_modules,
    )
    model = get_peft_model(model, lora_config)
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total_params = sum(p.numel() for p in model.parameters())
    logger.info(
        "LoRA injected: %d trainable / %d total params (%.2f%%)",
        trainable_params,
        total_params,
        100.0 * trainable_params / total_params,
    )
    return model


def merge_lora_into_state_dict(
    base_state_dict: Dict[str, torch.Tensor],
    lora_state_dict: Dict[str, torch.Tensor],
    alpha: float = 1.0,
    device: str = "cpu",
    dtype: torch.dtype = torch.bfloat16,
) -> Dict[str, torch.Tensor]:
    """Merge LoRA adapter weights into a base model's state dict.

    Reconstructs the full-rank weight update from the LoRA low-rank factors
    (B @ A) and adds it to the base weight with the given scaling alpha.

    Args:
        base_state_dict: State dict of the base (pretrained) model.
        lora_state_dict: State dict containing LoRA adapter weights.
        alpha: Scaling factor for the LoRA contribution.
        device: Device to perform computation on.
        dtype: Data type for the merged weights.

    Returns:
        Merged state dict with LoRA weights folded into the base model.
    """
    # Build mapping from target weight name -> (lora_B_key, lora_A_key)
    lora_name_map: Dict[str, tuple] = {}
    for key in lora_state_dict:
        if ".lora_B." not in key:
            continue
        clean_key = key.replace("base_model.model.", "")
        parts = clean_key.split(".")
        try:
            lora_b_idx = parts.index("lora_B")
        except ValueError:
            continue
        # Reconstruct target parameter name by removing lora_B and rank index
        target_parts = parts[:lora_b_idx] + parts[lora_b_idx + 2:]
        if target_parts[0] == "diffusion_model":
            target_parts = target_parts[1:]
        target_name = ".".join(target_parts)
        lora_a_key = key.replace(".lora_B.", ".lora_A.").replace("base_model.model.", "")
        lora_name_map[target_name] = (key, lora_a_key)

    merged_state_dict = base_state_dict.copy()
    updated = 0

    for target_name, (lora_b_key, lora_a_key) in lora_name_map.items():
        if target_name not in merged_state_dict:
            logger.warning("Target key '%s' not in base model, skipping.", target_name)
            continue

        weight_orig = merged_state_dict[target_name].to(device=device, dtype=dtype)
        weight_up = lora_state_dict[lora_b_key].to(device=device, dtype=dtype)
        weight_down = lora_state_dict[lora_a_key].to(device=device, dtype=dtype)

        # Handle convolutional layers with 4D weights
        if len(weight_up.shape) == 4:
            weight_up = weight_up.squeeze(-1).squeeze(-1)
            weight_down = weight_down.squeeze(-1).squeeze(-1)
            lora_weight = alpha * (weight_up @ weight_down).unsqueeze(-1).unsqueeze(-1)
        else:
            lora_weight = alpha * (weight_up @ weight_down)

        merged_state_dict[target_name] = weight_orig + lora_weight
        updated += 1

    logger.info("Merged %d LoRA adapters into base model.", updated)
    return merged_state_dict
