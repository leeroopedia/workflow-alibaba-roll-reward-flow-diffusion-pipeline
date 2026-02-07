# Reward Flow Diffusion Pipeline

> Fine-tune video diffusion models using reinforcement learning reward signals with LoRA parameter-efficient training.

## Overview

### What is this?

This pipeline trains a video diffusion model (Wan2.2) to generate videos that better preserve specific visual qualities -- such as face identity consistency -- by using reward signals from a visual quality scorer. Instead of traditional supervised training, it uses a reward flow technique that backpropagates reward gradients through part of the diffusion denoising process, updating only lightweight LoRA adapters for efficiency.

### Why use this?

Pretrained video diffusion models generate high-quality videos but lack control over specific quality metrics. If you need generated videos to consistently preserve face identity, maintain visual coherence, or optimize for any measurable visual quality, this pipeline lets you steer the model toward those goals without full model retraining. LoRA keeps the process memory-efficient, and the reward flow technique makes gradient computation tractable for diffusion models.

### When to use this?

Use this pipeline when you have:
- A pretrained video diffusion model (e.g., Wan2.2-14B)
- A reward scorer that evaluates generated video quality (e.g., face identity preservation)
- GPU resources for training (multi-GPU with DeepSpeed recommended)

**Example use cases:**
- Improving face identity consistency in generated videos
- Optimizing video generation for specific visual quality metrics
- Fine-tuning diffusion models with human preference reward signals
- Research on reward-guided diffusion model optimization

---

## Quick Start

### Prerequisites

- Python 3.10+
- CUDA-capable GPU(s) with 40+ GB VRAM (A100/H100 recommended)
- Pretrained Wan2.2 model components (DiT, VAE, T5 encoder, CLIP)
- Face analysis ONNX models (SCRFD, ArcFace, Landmark from [InsightFace](https://github.com/deepinsight/insightface))

### Installation

```bash
git clone https://github.com/leeroopedia/workflow-alibaba-roll-reward-flow-diffusion-pipeline.git
cd workflow-alibaba-roll-reward-flow-diffusion-pipeline
pip install -r requirements.txt
```

You also need [DiffSynth-Studio](https://github.com/modelscope/DiffSynth-Studio) installed:
```bash
pip install diffsynth
```

### Basic Usage

```bash
# Train with default configuration
python scripts/train.py --config config/default.yaml

# Override key parameters
python scripts/train.py --config config/default.yaml --max-steps 100 --learning-rate 1e-6

# Merge LoRA weights after training
python scripts/merge_lora.py \
    --lora-path output/checkpoints/checkpoint-100/diffusion_module.pth \
    --base-model-path /path/to/base_model.safetensors \
    --output-path /path/to/merged_model.safetensors

# Merge sharded model files
python scripts/merge_shards.py \
    --shard-dir /path/to/shards/ \
    --output-path /path/to/merged_model.safetensors \
    --num-shards 6
```

---

## Project Structure

```
workflow-alibaba-roll-reward-flow-diffusion-pipeline/
├── README.md
├── requirements.txt
├── .gitignore
├── config/
│   └── default.yaml              # Default training configuration
├── src/
│   ├── __init__.py
│   ├── data/
│   │   ├── __init__.py
│   │   └── dataset.py            # Video dataset loading and collation
│   ├── models/
│   │   ├── __init__.py
│   │   ├── diffusion_module.py   # WAN training module with reward flow
│   │   ├── euler_scheduler.py    # Custom Euler denoising scheduler
│   │   └── lora.py               # LoRA injection and weight merging
│   ├── reward/
│   │   ├── __init__.py
│   │   └── face_analysis.py      # Face detection, recognition, and scoring
│   ├── training/
│   │   ├── __init__.py
│   │   ├── config.py             # Configuration dataclasses
│   │   └── trainer.py            # Training loop orchestration
│   └── utils/
│       ├── __init__.py
│       └── video.py              # Video I/O utilities
├── scripts/
│   ├── train.py                  # Main training entry point
│   ├── merge_lora.py             # Merge LoRA weights into base model
│   └── merge_shards.py           # Consolidate sharded checkpoints
└── tests/
    └── test_config.py            # Configuration validation tests
```

**Why this structure?** This is an ML training workflow, so the structure follows ML project conventions: `config/` for experiment settings, `src/` organized by responsibility (data, models, reward, training, utils), and `scripts/` for clear entry points. The separation of reward scoring (`src/reward/`) from model architecture (`src/models/`) makes it straightforward to swap in different reward functions.

---

## Configuration

All training parameters are set in `config/default.yaml`. Key sections:

### Key Parameters

| Parameter | Description | Default |
|-----------|-------------|---------|
| `max_steps` | Maximum training steps | `200` |
| `train_batch_size` | Global batch size | `8` |
| `max_grad_norm` | Gradient clipping threshold | `1.0` |
| `model.lora_rank` | LoRA decomposition rank | `32` |
| `model.lora_target_modules` | LoRA target layers | `q,k,v,o,ffn.0,ffn.2` |
| `model.num_inference_steps` | Euler denoising steps | `8` |
| `model.mid_timestep` | Gradient boundary (steps before: frozen) | `4` |
| `model.final_timestep` | Last denoising step | `7` |
| `optimizer.learning_rate` | Peak learning rate | `2.5e-6` |
| `optimizer.lr_scheduler_type` | LR schedule type | `constant` |
| `checkpoint.save_steps` | Checkpoint interval | `25` |

---

## Detailed Usage

### Step-by-Step Guide

#### 1. Prepare Model Components

Create a JSON file listing paths to the four Wan2.2 model components:

```json
[
    "/path/to/t5_encoder",
    "/path/to/vae",
    "/path/to/dit_transformer",
    "/path/to/clip_encoder"
]
```

#### 2. Prepare Face Analysis Models

Download the InsightFace ONNX models into a single directory:
- `scrfd_10g_bnkps.onnx` (face detection)
- `glintr100.onnx` (face recognition)
- `2d106det.onnx` (landmark detection)

#### 3. Prepare Dataset

Create a CSV metadata file pointing to your video data. The dataset should contain video-prompt pairs where each video has faces you want the model to learn to preserve.

#### 4. Configure and Train

Edit `config/default.yaml` to set your model paths, reward model path, tokenizer path, and dataset metadata path, then run:

```bash
python scripts/train.py --config config/default.yaml
```

#### 5. Merge and Deploy

After training, merge the LoRA weights into the base model:

```bash
python scripts/merge_lora.py \
    --lora-path output/checkpoints/checkpoint-200/diffusion_module.pth \
    --base-model-path /path/to/dit_transformer/diffusion_pytorch_model.safetensors \
    --output-path /path/to/merged_dit.safetensors
```

The merged model can be loaded directly by the Wan2.2 inference pipeline without LoRA overhead.

### How the Reward Flow Works

The reward flow technique optimizes the diffusion model by:

1. **Truncated gradient computation**: Only the last few denoising steps (from `mid_timestep` to `final_timestep`) compute gradients. Earlier steps run in `torch.no_grad()` mode for efficiency.

2. **Reward scoring**: Generated video frames are decoded and evaluated by the face analysis pipeline, which computes cosine similarity between generated and reference face embeddings.

3. **KL regularization**: For gradient-enabled steps, the pipeline compares LoRA-adapted and base model predictions, computing a KL divergence penalty to prevent the model from drifting too far from the pretrained distribution.

4. **Combined loss**: `loss = -(face_score - 0.54) / 0.16 * 0.1 + kl_loss`

---

## Development

### Running Tests

```bash
pytest tests/
```

### Code Style

This project follows PEP 8 with a 119-character line limit. Type hints are required on all function signatures.

---

## References

- [Alibaba ROLL Framework](https://github.com/alibaba/ROLL) - Source RL framework for LLMs and diffusion models
- [DiffSynth-Studio](https://github.com/modelscope/DiffSynth-Studio) - Diffusion model synthesis toolkit
- [InsightFace](https://github.com/deepinsight/insightface) - Face analysis models
- [LoRA: Low-Rank Adaptation](https://arxiv.org/abs/2106.09685) - Parameter-efficient fine-tuning
- [DeepSpeed](https://github.com/microsoft/DeepSpeed) - Distributed training optimization

---

## License

This project is provided for educational and research purposes. Please refer to the licenses of the underlying models and frameworks (ROLL, DiffSynth-Studio, InsightFace) for usage terms.
