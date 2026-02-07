"""Tests for pipeline configuration validation."""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.training.config import (
    CheckpointConfig,
    DataConfig,
    ModelConfig,
    OptimizerConfig,
    RewardFLConfig,
)


class TestRewardFLConfig:
    """Tests for the RewardFLConfig dataclass."""

    def test_default_values(self) -> None:
        """Default config should have expected values."""
        config = RewardFLConfig()
        assert config.seed == 42
        assert config.max_steps == 200
        assert config.train_batch_size == 8
        assert config.max_grad_norm == 1.0
        assert config.model.lora_rank == 32
        assert config.optimizer.learning_rate == 2.5e-6

    def test_validate_missing_model_paths(self) -> None:
        """Validation should fail when model_paths is None."""
        config = RewardFLConfig()
        with pytest.raises(ValueError, match="model.model_paths"):
            config.validate()

    def test_validate_missing_tokenizer(self) -> None:
        """Validation should fail when tokenizer_path is None."""
        config = RewardFLConfig()
        config.model.model_paths = "/some/path.json"
        with pytest.raises(ValueError, match="model.tokenizer_path"):
            config.validate()

    def test_validate_missing_reward_model(self) -> None:
        """Validation should fail when reward_model_path is None."""
        config = RewardFLConfig()
        config.model.model_paths = "/some/path.json"
        config.model.tokenizer_path = "/some/tokenizer"
        with pytest.raises(ValueError, match="model.reward_model_path"):
            config.validate()

    def test_validate_missing_data_path(self) -> None:
        """Validation should fail when metadata_path is None."""
        config = RewardFLConfig()
        config.model.model_paths = "/some/path.json"
        config.model.tokenizer_path = "/some/tokenizer"
        config.model.reward_model_path = "/some/reward"
        with pytest.raises(ValueError, match="data.metadata_path"):
            config.validate()

    def test_validate_invalid_max_steps(self) -> None:
        """Validation should fail when max_steps <= 0."""
        config = RewardFLConfig(max_steps=0)
        config.model.model_paths = "/some/path.json"
        config.model.tokenizer_path = "/some/tokenizer"
        config.model.reward_model_path = "/some/reward"
        config.data.metadata_path = "/some/data.csv"
        with pytest.raises(ValueError, match="max_steps"):
            config.validate()

    def test_validate_success(self) -> None:
        """Validation should pass with all required fields set."""
        config = RewardFLConfig()
        config.model.model_paths = "/some/path.json"
        config.model.tokenizer_path = "/some/tokenizer"
        config.model.reward_model_path = "/some/reward"
        config.data.metadata_path = "/some/data.csv"
        config.validate()  # Should not raise


class TestModelConfig:
    """Tests for the ModelConfig dataclass."""

    def test_defaults(self) -> None:
        """ModelConfig should have expected defaults."""
        mc = ModelConfig()
        assert mc.lora_rank == 32
        assert mc.num_inference_steps == 8
        assert mc.mid_timestep == 4
        assert mc.final_timestep == 7
        assert mc.lora_base_model == "dit2"
        assert "q" in mc.lora_target_modules

    def test_custom_values(self) -> None:
        """ModelConfig should accept custom values."""
        mc = ModelConfig(lora_rank=64, num_inference_steps=16)
        assert mc.lora_rank == 64
        assert mc.num_inference_steps == 16


class TestOptimizerConfig:
    """Tests for the OptimizerConfig dataclass."""

    def test_defaults(self) -> None:
        """OptimizerConfig should have expected defaults."""
        oc = OptimizerConfig()
        assert oc.learning_rate == 2.5e-6
        assert oc.lr_scheduler_type == "constant"
        assert oc.warmup_steps == 10


class TestCheckpointConfig:
    """Tests for the CheckpointConfig dataclass."""

    def test_defaults(self) -> None:
        """CheckpointConfig should have expected defaults."""
        cc = CheckpointConfig()
        assert cc.save_steps == 25
        assert cc.max_to_keep == 5
