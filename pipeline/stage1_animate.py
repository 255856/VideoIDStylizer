"""Stage 1: Coarse animation generation with latent checkpointing.

Generates a temporally consistent video using AnimateDiff via the native
AnimationPipeline.__call__ method, saving intermediate latents at a
configurable stop_step for Stage 2.
"""

import os
import sys
from datetime import datetime

import torch
import numpy as np
from omegaconf import OmegaConf
from einops import rearrange

_script_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_animatediff_dir = os.path.join(_script_dir, "third_party", "AnimateDiff")
sys.path.insert(0, _animatediff_dir)
sys.path.insert(0, os.path.join(_animatediff_dir, "animatediff"))

from diffusers import AutoencoderKL, DDIMScheduler, EulerDiscreteScheduler, PNDMScheduler
from transformers import CLIPTextModel, CLIPTokenizer

from third_party.AnimateDiff.animatediff.models.unet import UNet3DConditionModel
from third_party.AnimateDiff.animatediff.pipelines.pipeline_animation import AnimationPipeline
from third_party.AnimateDiff.animatediff.utils.util import load_weights

from pipeline.latent_utils import save_latents, latents_to_video, save_video_frames

SCHEDULER_DICT = {
    "DDIM": DDIMScheduler,
    "Euler": EulerDiscreteScheduler,
    "PNDM": PNDMScheduler,
}


class Stage1Animator:
    """Stage 1: Generates a coarse animated video and saves intermediate latents."""

    def __init__(self, config: dict, device="cuda"):
        self.config = config
        self.device = torch.device(device if torch.cuda.is_available() else "cpu")
        self.pipeline = None
        self._setup_pipeline()

    def _setup_pipeline(self):
        cfg = self.config["stage1"]
        sd_model = cfg.get("model", "runwayml/stable-diffusion-v1-5")
        motion_module = cfg.get("motion_module", "v3_sd15_mm.ckpt")
        dreambooth_model = cfg.get("dreambooth_model", "")
        lora_model = cfg.get("lora_model", "")
        lora_alpha = cfg.get("lora_alpha", 0.8)
        sampler = cfg.get("sampler", "DDIM")

        basedir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        motion_dir = os.path.join(basedir, "third_party", "AnimateDiff", "models", "Motion_Module")
        db_dir = os.path.join(basedir, "third_party", "AnimateDiff", "models", "DreamBooth_LoRA")

        if "v2" in motion_module:
            inference_config = os.path.join(_animatediff_dir, "configs", "inference", "inference-v2.yaml")
        elif "v3" in motion_module:
            inference_config = os.path.join(_animatediff_dir, "configs", "inference", "inference-v3.yaml")
        else:
            inference_config = os.path.join(_animatediff_dir, "configs", "inference", "inference-v1.yaml")

        unet = UNet3DConditionModel.from_pretrained_2d(
            sd_model, subfolder="unet",
            unet_additional_kwargs=OmegaConf.load(inference_config).unet_additional_kwargs,
        )

        scheduler_cls = SCHEDULER_DICT[sampler]
        scheduler_kwargs = OmegaConf.load(inference_config).noise_scheduler_kwargs
        if scheduler_cls == EulerDiscreteScheduler:
            scheduler_kwargs.pop("steps_offset", None)
            scheduler_kwargs.pop("clip_sample", None)
        elif scheduler_cls == PNDMScheduler:
            scheduler_kwargs.pop("clip_sample", None)

        pipeline = AnimationPipeline(
            unet=unet,
            vae=AutoencoderKL.from_pretrained(sd_model, subfolder="vae"),
            text_encoder=CLIPTextModel.from_pretrained(sd_model, subfolder="text_encoder"),
            tokenizer=CLIPTokenizer.from_pretrained(sd_model, subfolder="tokenizer"),
            scheduler=scheduler_cls(**scheduler_kwargs),
        )

        pipeline = load_weights(
            pipeline,
            motion_module_path=os.path.join(motion_dir, motion_module) if motion_module else "",
            dreambooth_model_path=os.path.join(db_dir, dreambooth_model) if dreambooth_model else "",
            lora_model_path=os.path.join(db_dir, lora_model) if lora_model else "",
            lora_alpha=float(lora_alpha),
        )

        pipeline.to(self.device)
        pipeline.unet.to(dtype=torch.float16)
        pipeline.text_encoder.to(dtype=torch.float16)
        self.pipeline = pipeline

        # Motion module weight diagnostics
        mm_params = {}
        for name, param in pipeline.unet.named_parameters():
            if "motion_modules." in name:
                mm_params[name] = param
        if mm_params:
            mm_weights = torch.cat([p.data.float().flatten() for p in mm_params.values()])
            print(f"[Stage1] Motion module: {len(mm_params)} params, "
                  f"mean={mm_weights.mean().item():.6f}, std={mm_weights.std().item():.6f}, "
                  f"zeros={(mm_weights==0).sum().item()}/{mm_weights.numel()}")
        else:
            print("[Stage1] WARNING: No motion_modules. parameters found in UNet!")

        # VRAM optimizations
        pipeline.enable_vae_slicing()
        pipeline.vae.enable_tiling()
        pipeline.unet.set_attention_slice("auto")

        # xformers if available
        try:
            from diffusers.utils.import_utils import is_xformers_available
            if is_xformers_available():
                pipeline.unet.enable_xformers_memory_efficient_attention()
                print("[Stage1] xformers enabled")
        except Exception:
            pass

        # Device diagnostics
        _unet_dev = next(pipeline.unet.parameters()).device
        _vae_dev = next(pipeline.vae.parameters()).device
        _te_dev = next(pipeline.text_encoder.parameters()).device
        _vram = torch.cuda.memory_allocated() / 1e9 if torch.cuda.is_available() else 0
        _vram_total = torch.cuda.get_device_properties(0).total_memory / 1e9 if torch.cuda.is_available() else 0
        print(f"[Stage1] Pipeline loaded on {self.device}")
        print(f"[Stage1] Device check - UNet: {_unet_dev}, VAE: {_vae_dev}, TextEnc: {_te_dev}")
        print(f"[Stage1] VRAM: {_vram:.2f} GB / {_vram_total:.2f} GB")

    @torch.no_grad()
    def run(self, seed: int = None) -> dict:
        """Run Stage 1 using the native AnimationPipeline.__call__ method.

        Uses the callback mechanism to save intermediate latents at stop_step.
        """
        cfg = self.config["stage1"]
        output_cfg = cfg.get("output", {})

        latents_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                                   output_cfg.get("latents_dir", "data/latents/"))
        coarse_video_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                                        output_cfg.get("coarse_video_dir", "data/outputs/stage1_coarse/"))
        os.makedirs(latents_dir, exist_ok=True)
        os.makedirs(coarse_video_dir, exist_ok=True)

        if seed is not None:
            generator = torch.Generator(device=self.device).manual_seed(seed)
        else:
            generator = None
            seed = torch.initial_seed()

        stop_step = cfg.get("stop_step", 6)
        num_inference_steps = cfg.get("num_inference_steps", 25)
        video_length = cfg.get("video_length", 16)
        guidance_scale = cfg.get("guidance_scale", 5.0)
        width = cfg.get("width", 512)
        height = cfg.get("height", 512)
        fps = cfg.get("fps", 16)

        prompt = cfg.get("prompt", "a person")
        negative_prompt = cfg.get("negative_prompt", "")

        # Use callback to save intermediate latents at stop_step
        saved_latents_path = [None]

        def checkpoint_callback(step_idx, timestep, latents_cb):
            if step_idx == stop_step - 1:
                saved_latents_path[0] = save_latents(latents_cb.clone(), stop_step, latents_dir)

        print(f"[Stage1] Starting denoising: {num_inference_steps} steps, "
              f"checkpoint at step {stop_step}, video_length={video_length}")

        result = self.pipeline(
            prompt=prompt,
            video_length=video_length,
            height=height,
            width=width,
            num_inference_steps=num_inference_steps,
            guidance_scale=guidance_scale,
            negative_prompt=negative_prompt,
            generator=generator,
            callback=checkpoint_callback,
            callback_steps=1,
        )

        print("[Stage1] Denoising done. Saving video...")

        video = result.videos
        if isinstance(video, np.ndarray):
            video = torch.from_numpy(video)
        coarse_video_path = os.path.join(coarse_video_dir, f"stage1_coarse_{datetime.now().strftime('%Y%m%d_%H%M%S')}.mp4")
        save_video_frames(video, coarse_video_path, fps=fps)
        print(f"[Stage1] Video saved to {coarse_video_path}")

        return {
            "latents_path": saved_latents_path[0],
            "coarse_video_path": coarse_video_path,
            "config": cfg,
            "seed": seed,
            "stop_step": stop_step,
        }
