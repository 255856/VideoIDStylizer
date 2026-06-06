# VideoIDStylizer

**Text-to-Video Animation with Identity-Preserving Face Injection**

A two-stage pipeline that generates temporally-consistent animated video from text prompts and injects a specific person's face identity using IP-Adapter-FaceID with spatial masking.

[![Python](https://img.shields.io/badge/Python-3.8+-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-red.svg)](https://pytorch.org/)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

---

## Architecture

```
┌─────────────────────────────────────────────────────────┐
│  Stage 1: Coarse Animation (AnimateDiff)                │
│                                                         │
│  Text Prompt ──> CLIP Text Encoder ──> 3D UNet          │
│                      + Motion Module v3                  │
│                      + DreamBooth LoRA                   │
│                           │                              │
│                     Intermediate Latents                 │
│                     (saved at stop_step)                 │
│                           │                              │
│                     Coarse Video (8-16 frames)           │
└─────────────────────────────────────────────────────────┘
                           │
                           ▼
┌─────────────────────────────────────────────────────────┐
│  Stage 2: Identity Injection (IP-Adapter-FaceID)        │
│                                                         │
│  Face Image ──> ArcFace ──> MLPProjModel ──> 4 tokens   │
│                    512-dim          (4, 768)             │
│                           │                              │
│  Resume from Stage 1 latents ──> 3D UNet                │
│     + IP Cross-Attention (decoupled)                     │
│     + Spatial Face Mask (gaussian, auto-detected)        │
│     + Cosine Scale Schedule                              │
│                           │                              │
│                     Identity-Preserved Video             │
│                     + RIFE Interpolation (optional)      │
└─────────────────────────────────────────────────────────┘
```

**Key design decisions:**
- **Decoupled cross-attention**: IP tokens attend via separate `to_k_ip`/`to_v_ip` projections, added to text cross-attention output — no interference with text conditioning
- **Spatial face mask**: Gaussian mask centered on detected face bbox limits FaceID to face region, preserving background quality
- **Cosine scale schedule**: FaceID scale ramps from 35%→100% over denoising steps — early steps preserve structure, late steps inject identity
- **Frame interpolation**: Generate 8 high-quality UNet frames, extend to 24 via RIFE — avoids O(n²) temporal attention degradation

---

## Features

- **Text-to-Video Generation**: Generate temporally consistent animated videos from text prompts using AnimateDiff + Motion Module v3
- **Face Identity Injection**: Replace generated face with a reference person's identity via IP-Adapter-FaceID (ArcFace encoding)
- **DreamBooth Stylization**: Apply DreamBooth LoRA weights for character style consistency
- **Spatial Face Masking**: Auto-detects face position in generated frames and applies gaussian attention mask
- **Cosine Scale Scheduling**: Ramp FaceID strength from low→high for blur-free identity injection
- **Frame Interpolation**: Extend 8 frames → 24 frames via RIFE neural interpolation (optional)
- **TIC Metrics**: Built-in Temporal Identity Consistency evaluation (≥0.93 achieved)

---

## Model Downloads

| Model | Source | Size | Path |
|-------|--------|------|------|
| Stable Diffusion 1.5 | [runwayml/stable-diffusion-v1-5](https://huggingface.co/runwayml/stable-diffusion-v1-5) | ~5 GB | auto-downloaded by diffusers |
| Motion Module v3 | [guoyww/animatediff](https://huggingface.co/guoyww/animatediff) | ~1.3 GB | `third_party/AnimateDiff/models/Motion_Module/v3_sd15_mm.ckpt` |
| DreamBooth LoRA | [AnimateDiff models](https://civitai.com/) | ~150 MB | `third_party/AnimateDiff/models/DreamBooth_LoRA/*.safetensors` |
| IP-Adapter-FaceID SD1.5 | [h94/IP-Adapter-FaceID](https://huggingface.co/h94/IP-Adapter-FaceID) | ~1.5 GB | `checkpoints/models/ip-adapter-faceid_sd15.bin` |
| IP-Adapter SD1.5 (CLIP path) | [h94/IP-Adapter](https://huggingface.co/h94/IP-Adapter) | ~1.5 GB | `checkpoints/models/ip-adapter_sd15.bin` |
| ArcFace (insightface) | auto-download by insightface | ~300 MB | `~/.insightface/models/buffalo_l/` |
| RIFE (optional interpolation) | `pip install torchrife` | ~50 MB | auto-downloaded |

**AnimateDiff source code**: Clone [AnimateDiff](https://github.com/guoyww/animatediff) into `third_party/AnimateDiff/`.

```bash
# Clone AnimateDiff
git clone https://github.com/guoyww/animatediff.git third_party/AnimateDiff

# Download Motion Module v3
wget https://huggingface.co/guoyww/animatediff/resolve/main/v3_sd15_mm.ckpt \
  -O third_party/AnimateDiff/models/Motion_Module/v3_sd15_mm.ckpt

# Download IP-Adapter-FaceID checkpoint
wget https://huggingface.co/h94/IP-Adapter-FaceID/resolve/main/ip-adapter-faceid_sd15.bin \
  -O checkpoints/models/ip-adapter-faceid_sd15.bin

# Download IP-Adapter SD1.5 (for CLIP-based encoding)
wget https://huggingface.co/h94/IP-Adapter/resolve/main/models/ip-adapter_sd15.bin \
  -O checkpoints/models/ip-adapter_sd15.bin
```

---

## Quick Start

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Download Models

Follow the [Model Downloads](#model-downloads) section above. Required minimum:
- SD1.5 (auto-downloaded)
- Motion Module v3
- IP-Adapter-FaceID checkpoint
- AnimateDiff source code in `third_party/AnimateDiff/`

### 3. Configure

Edit `configs/stage1_animate.yaml` and `configs/stage2_identity.yaml` to match your paths and preferences.

### 4. Run Web Interface

```bash
python app/gradio_app.py
```

Open `http://127.0.0.1:7860` in your browser.

### 5. Command Line Pipeline

```bash
# Run full two-stage pipeline
python scripts/run_full_pipeline.py \
  --face-image data/input_faces/face.jpg \
  --output-dir data/outputs/

# Calculate TIC metrics on generated video
python scripts/calculate_tic.py --video data/outputs/stage2_final/video.mp4

# Run ablation study
python scripts/ablation.py --face-image data/input_faces/face.jpg --quick
```

---

## Ablation Results

The following table summarizes key ablation experiments. **TIC** (Temporal Identity Consistency) measures face identity stability across video frames (higher = more consistent). Tests run on a single NVIDIA GPU with 16 GB VRAM.

### Core Ablation: FaceID ON vs OFF

| Configuration | Stage 1 TIC | Stage 2 TIC | Δ |
|--------------|:----------:|:----------:|:--:|
| FaceID OFF (text-only) | 0.8873 | 0.9485 | +0.0612 |
| FaceID ON (scale=1.0) | 0.8873 | 0.9256 | +0.0383 |
| FaceID ON (scale=2.0) | 0.8873 | **0.9467** | +0.0594 |
| FaceID ON (scale=3.0) | 0.8873 | 0.8046 | -0.0827 |

> FaceID at scale=2.0 approaches text-only identity consistency while injecting the reference face. Scale=3.0 oversaturates, dropping TIC below baseline.

### Stop Step: Stage 1 vs Stage 2 Allocation

| Stop Step | Stage 2 Steps | Stage 1 TIC | Stage 2 TIC |
|:---------:|:------------:|:----------:|:----------:|
| 6 | 19 | 0.8873 | **0.9467** |
| 8 | 17 | 0.8873 | 0.9357 |
| 10 | 15 | 0.8873 | 0.9372 |
| 12 | 13 | 0.8873 | 0.9377 |
| 14 | 11 | 0.8873 | 0.9393 |

> Earlier stop (lower step) gives Stage 2 more denoising steps, resulting in better identity injection. Stop step=6 is optimal.

### CFG Scale Impact

| Stage 1 CFG | Stage 1 TIC | Stage 2 TIC (FaceID ON) | Stage 2 TIC (FaceID OFF) |
|:----------:|:----------:|:----------------------:|:------------------------:|
| 5 | 0.8689 | **0.9325** | 0.9319 |
| 9 | 0.8273 | 0.8344 | 0.8375 |
| 13 | 0.8864 | 0.8483 | — |

> Higher CFG (>9) reduces temporal consistency. CFG=5 is the sweet spot.

### Inference Steps

| Steps | Stage 1 TIC | Stage 2 TIC |
|:-----:|:----------:|:----------:|
| 25 | 0.8689 | **0.9325** |
| 30 | 0.8689 | 0.9325 |
| 35 | 0.6901 | 0.7689 |
| 40 | 0.8641 | 0.9072 |
| 45 | 0.8663 | 0.9108 |

> 25-30 steps is optimal. Above 35, temporal consistency degrades.

### Optimal Configuration

| Parameter | Recommended Value |
|-----------|:-----------------:|
| Inference Steps | 25 |
| CFG Scale (Stage 1) | 5.0 |
| CFG Scale (Stage 2) | 3.0 |
| Stop Step | 6 |
| Use FaceID | True |
| FaceID Scale | 2.0 - 2.5 |
| FaceID Schedule | Cosine (min 0.35) |
| Identity Scale | 1.0 |

---

## Project Structure

```
VideoIDStylizer/
├── app/                    # Gradio web interface
│   ├── gradio_app.py       # Main web app
│   └── utils.py            # File I/O utilities
├── configs/                # YAML configuration files
│   ├── base_config.yaml
│   ├── stage1_animate.yaml
│   └── stage2_identity.yaml
├── pipeline/               # Core pipeline modules
│   ├── stage1_animate.py   # Stage 1: AnimateDiff coarse video
│   ├── stage2_identity.py  # Stage 2: IP-Adapter identity injection
│   ├── attention_utils.py  # UNet attention injection utilities
│   ├── latent_utils.py     # Latent save/load/video conversion
│   └── interpolate.py      # RIFE frame interpolation
├── models/                 # Model definitions
│   ├── ip_cross_attention.py  # IP-Adapter decoupled cross-attention
│   ├── ip_adapter_3d.py       # IP-Adapter resampler & processor
│   ├── image_proj_sd15.py     # CLIP image projection (h94)
│   ├── faceid_proj.py         # FaceID ArcFace projection
│   └── unet_patches.py        # UNet monkey-patch utilities
├── losses/                 # Loss functions
│   ├── face_detector.py       # InsightFace wrapper
│   └── adaptive_face_loss.py  # Per-step face loss optimization
├── metrics/                # Evaluation metrics
│   ├── tic.py                 # Temporal Identity Consistency
│   └── lpips_wrapper.py       # LPIPS perceptual similarity
├── scripts/                # CLI scripts
│   ├── run_full_pipeline.py   # End-to-end pipeline runner
│   ├── ablation.py            # Ablation study runner
│   └── calculate_tic.py       # TIC metric calculator
├── requirements.txt
└── README.md
```

---

## Parameter Reference

### Stage 1: Animation

| Parameter | Type | Default | Description |
|-----------|------|:------:|-------------|
| `prompt` | str | — | Text prompt for video generation |
| `negative_prompt` | str | — | Negative prompt (unwanted attributes) |
| `num_inference_steps` | int | 25 | Total denoising steps (25-30 recommended) |
| `guidance_scale` | float | 5.0 | CFG scale (5-7 recommended) |
| `stop_step` | int | 6 | Step at which Stage 1 stops and saves latents |
| `video_length` | int | 8 | Number of UNet output frames (8 recommended) |
| `fps` | int | 8 | Output video FPS |
| `dreambooth_model` | str | — | DreamBooth LoRA checkpoint filename |

### Stage 2: Identity Injection

| Parameter | Type | Default | Description |
|-----------|------|:------:|-------------|
| `use_faceid` | bool | True | Use FaceID (ArcFace) or CLIP encoding |
| `faceid_scale` | float | 2.5 | Max FaceID IP attention scale (cosine-scheduled) |
| `faceid_scale_schedule` | bool | True | Cosine ramp from min→max over denoising steps |
| `faceid_scale_min_ratio` | float | 0.35 | Starting ratio of face_scale (35% of max) |
| `guidance_scale` | float | 3.0 | Stage 2 CFG (lower = stronger IP-Adapter influence) |
| `identity_scale` | float | 1.0 | IP-Adapter cross-attention weight (CLIP path only) |

### Interpolation

| Parameter | Type | Default | Description |
|-----------|------|:------:|-------------|
| `interpolation.target_frames` | int | 24 | Output frame count after RIFE interpolation (0=disabled) |

---

## VRAM Requirements

| Mode | VRAM Usage | Notes |
|------|:--------:|-------|
| Stage 1 only (8 frames, 512×512) | ~4.5 GB | AnimateDiff + Motion Module v3 |
| Stage 2 only (resume + FaceID) | ~3.5 GB | Shares UNet with Stage 1 |
| Two-stage combined (shared UNet) | ~5.0 GB | Pipeline shared, not duplicated |
| + RIFE interpolation | ~5.5 GB | RIFE model ~0.5 GB |
| **Minimum GPU** | **8 GB VRAM** | With attention slicing + VAE tiling |

---

## Acknowledgments

This project builds on top of excellent open-source work:

- [AnimateDiff](https://github.com/guoyww/animatediff) — Video animation with temporal consistency
- [IP-Adapter](https://github.com/tencent-ailab/IP-Adapter) — Decoupled image prompt cross-attention
- [IP-Adapter-FaceID](https://huggingface.co/h94/IP-Adapter-FaceID) — ArcFace-based identity injection
- [InsightFace](https://github.com/deepinsight/insightface) — Face detection and ArcFace recognition
- [Stable Diffusion](https://huggingface.co/runwayml/stable-diffusion-v1-5) — Text-to-image base model
- [RIFE](https://github.com/hzwer/Practical-RIFE) — Real-time intermediate flow estimation

---

**Made by 陈吉春 (cxxy131) · 2026**
