"""Custom Euler scheduler for reward flow diffusion training.

Implements a flow-matching Euler discrete scheduler with configurable timestep
shifting, used to control the denoising trajectory during reward flow training.
"""

import numpy as np
import torch
from torch import Tensor

from diffusers import FlowMatchEulerDiscreteScheduler


def unsqueeze_to_ndim(in_tensor: Tensor, tgt_n_dim: int) -> Tensor:
    """Unsqueeze a tensor to a target number of dimensions.

    Args:
        in_tensor: Input tensor.
        tgt_n_dim: Target number of dimensions.

    Returns:
        Tensor with the target number of dimensions.
    """
    if in_tensor.ndim >= tgt_n_dim:
        return in_tensor
    return in_tensor[(...,) + (None,) * (tgt_n_dim - in_tensor.ndim)]


def get_timesteps(num_steps: int, max_steps: int = 1000) -> np.ndarray:
    """Generate linearly spaced timesteps from max to 0.

    Args:
        num_steps: Number of denoising steps.
        max_steps: Maximum timestep value (noise schedule upper bound).

    Returns:
        Array of timestep values of length num_steps + 1.
    """
    return np.linspace(max_steps, 0, num_steps + 1, dtype=np.float32)


def timestep_shift(timesteps: Tensor, shift: float = 1.0) -> Tensor:
    """Apply timestep shifting to alter the noise schedule.

    Shifts the timestep distribution to control the denoising dynamics.
    A shift > 1 concentrates more steps at higher noise levels.

    Args:
        timesteps: Original normalized timestep values in [0, 1].
        shift: Shift parameter controlling the schedule shape.

    Returns:
        Shifted timestep values.
    """
    return shift * timesteps / (1 + (shift - 1) * timesteps)


class EulerScheduler(FlowMatchEulerDiscreteScheduler):
    """Euler scheduler with configurable timestep shifting for reward flow training.

    Extends HuggingFace's FlowMatchEulerDiscreteScheduler with custom timestep
    shifting and a simplified step function for diffusion denoising.

    Args:
        num_train_timesteps: Total number of training timesteps.
        shift: Timestep shift parameter (higher values focus on high-noise steps).
        device: Device to place scheduler tensors on.
    """

    def __init__(
        self,
        num_train_timesteps: int,
        shift: float = 1.0,
        device: str = "cuda",
        **kwargs,
    ) -> None:
        super().__init__(num_train_timesteps=num_train_timesteps, shift=shift, **kwargs)
        self.init_noise_sigma = 1.0
        self.num_train_timesteps = num_train_timesteps
        self._shift = shift
        self.device = device
        self.training = True
        self.set_timesteps(num_inference_steps=num_train_timesteps)

    def set_shift(self, shift: float = 1.0) -> None:
        """Update the timestep shift parameter and recompute sigmas.

        Args:
            shift: New shift parameter value.
        """
        self.sigmas = self.timesteps_ori / self.num_train_timesteps
        self.sigmas = timestep_shift(self.sigmas, shift=shift)
        self.timesteps = self.sigmas * self.num_train_timesteps
        self._shift = shift

    def set_timesteps(
        self,
        num_inference_steps: int,
        device: str | None = None,
    ) -> None:
        """Configure the inference timestep schedule.

        Args:
            num_inference_steps: Number of denoising steps for inference.
            device: Device to place timestep tensors on.
        """
        timesteps = get_timesteps(
            num_steps=num_inference_steps,
            max_steps=self.num_train_timesteps,
        )
        self.timesteps = torch.from_numpy(timesteps).to(
            dtype=torch.float32, device=device or self.device
        )
        self.timesteps_ori = self.timesteps.clone()
        self.set_shift(self._shift)
        self._step_index = None
        self._begin_index = None

    def step(
        self,
        model_output: torch.FloatTensor,
        timestep: float | torch.FloatTensor,
        sample: torch.FloatTensor,
        **kwargs,
    ) -> torch.FloatTensor:
        """Perform one Euler denoising step.

        Computes x_{t-1} from x_t using the Euler method with the model's
        predicted noise.

        Args:
            model_output: Model's noise prediction at the current timestep.
            timestep: Current timestep value.
            sample: Current noisy sample (x_t).

        Returns:
            Denoised sample at the next timestep (x_{t-1}).

        Raises:
            ValueError: If integer timestep indices are passed instead of values.
        """
        if isinstance(timestep, (int, torch.IntTensor, torch.LongTensor)):
            raise ValueError(
                "Passing integer indices as timesteps to EulerScheduler.step() "
                "is not supported. Pass scheduler.timesteps values instead."
            )

        if self.step_index is None:
            self._init_step_index(timestep)

        sigma = unsqueeze_to_ndim(self.sigmas[self.step_index], sample.ndim).to(sample.device)
        sigma_next = unsqueeze_to_ndim(self.sigmas[self.step_index + 1], sample.ndim).to(sample.device)
        x_t_next = sample + (sigma_next - sigma) * model_output
        self._step_index += 1
        return x_t_next
