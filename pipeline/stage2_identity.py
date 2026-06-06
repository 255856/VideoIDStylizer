"""Stage 2: Identity injection and face refinement.

Resumes denoising from Stage 1's intermediate latents, injecting identity
information via an adapted IP-Adapter (Resampler 512→768 + IPAttnProcessor3D).
Optionally applies adaptive face-region-aware loss optimization per step.
"""

import os
import sys
import time
from datetime import datetime

import torch
import torch.nn.functional as F
import numpy as np
import cv2
from einops import rearrange
from omegaconf import OmegaConf

# Add AnimateDiff to path
_script_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_animatediff_dir = os.path.join(_script_dir, "third_party", "AnimateDiff")
sys.path.insert(0, _animatediff_dir)
sys.path.insert(0, os.path.join(_animatediff_dir, "animatediff"))

from diffusers import AutoencoderKL, DDIMScheduler, EulerDiscreteScheduler, PNDMScheduler
from transformers import CLIPTextModel, CLIPTokenizer

from third_party.AnimateDiff.animatediff.models.unet import UNet3DConditionModel
from third_party.AnimateDiff.animatediff.pipelines.pipeline_animation import AnimationPipeline
from third_party.AnimateDiff.animatediff.utils.util import load_weights

from pipeline.latent_utils import load_latents, save_latents, latents_to_video, save_video_frames
from pipeline.attention_utils import inject_ip_processor, restore_ip_processor, save_original_processors
from pipeline.interpolate import FrameInterpolator
from models.ip_cross_attention import set_face_mask_on_wrappers, update_face_scale_on_wrappers
from models.ip_adapter_3d import ResamplerSD15, IPAttnProcessor3D
from models.image_proj_sd15 import ImageProjSD15, load_ip_layers_into_wrappers
from models.faceid_proj import MLPProjModel, load_faceid_checkpoint
from losses.face_detector import FaceDetector
from losses.adaptive_face_loss import AdaptiveFaceLoss, compute_identity_loss

SCHEDULER_DICT = {
    "DDIM": DDIMScheduler,
    "Euler": EulerDiscreteScheduler,
    "PNDM": PNDMScheduler,
}


class Stage2IdentityRefiner:
    """Stage 2: Resumes denoising with identity injection and face refinement.

    If `pipeline` is provided (e.g. from Stage 1), it is reused instead of
    loading a second copy of the SD model, saving ~3.2 GB VRAM.
    """

    def __init__(self, config: dict, device="cuda", pipeline=None):
        self.config = config
        self.device = device
        self.pipeline = pipeline
        self.face_detector = None
        self.resampler = None
        self.ip_processor = None

        if self.pipeline is None:
            self._setup_pipeline()

        self._setup_identity_components()

    def _setup_pipeline(self):
        cfg = self.config["stage1"]
        sd_model = cfg.get("model", "runwayml/stable-diffusion-v1-5")
        motion_module = cfg.get("motion_module", "v3_sd15_mm.ckpt")
        dreambooth_model = cfg.get("dreambooth_model", "")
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
            lora_model_path="",
            lora_alpha=0.8,
        )

        pipeline.to(self.device)
        pipeline.unet.to(dtype=torch.float16)
        pipeline.text_encoder.to(dtype=torch.float16)
        self.pipeline = pipeline

    def _setup_identity_components(self):
        """Initialize identity injection components (lightweight, always called)."""
        s2_cfg = self.config.get("stage2", {})

        self.use_faceid = s2_cfg.get("use_faceid", False)
        self.num_face_tokens = 4

        if self.use_faceid:
            self._setup_faceid_components(s2_cfg)
        else:
            self._setup_clip_components(s2_cfg)

        self.face_detector = FaceDetector(device=self.device, det_size=(512, 512))

    def _setup_faceid_components(self, s2_cfg: dict):
        """FaceID: ArcFace 512-dim → MLPProjModel → 4 IP tokens."""
        self.faceid_proj = MLPProjModel().to(self.device).to(dtype=torch.float16)

        faceid_path = s2_cfg.get("faceid_checkpoint", "checkpoints/models/ip-adapter-faceid_sd15.bin")
        if not os.path.isabs(faceid_path):
            faceid_path = os.path.join(
                os.path.dirname(os.path.dirname(os.path.abspath(__file__))), faceid_path
            )

        if os.path.exists(faceid_path):
            ckpt = load_faceid_checkpoint(faceid_path)
            self.faceid_proj.load_state_dict(ckpt["image_proj"])
            self._faceid_ip_layers = ckpt["ip_layers"]
            self._h94_ip_layers = None
            print(f"[Stage2] Loaded FaceID checkpoint: {len(ckpt['ip_layers'])} ip_layers, {len(ckpt['lora'])} lora weights")
        else:
            self._faceid_ip_layers = None
            self._h94_ip_layers = None
            print(f"[Stage2] WARNING: FaceID checkpoint not found at {faceid_path}")

        self.faceid_scale = s2_cfg.get("faceid_scale", 0.5)
        self.ip_processor = IPAttnProcessor3D(
            hidden_size=768, cross_attention_dim=768,
            scale=self.faceid_scale,
            num_tokens=self.num_face_tokens,
        )

    def _setup_clip_components(self, s2_cfg: dict):
        """CLIP-based IP-Adapter (legacy): CLIP ViT-L/14 → ImageProjSD15 → 4 IP tokens."""
        from transformers import CLIPVisionModelWithProjection, CLIPImageProcessor

        self.clip_image_processor = CLIPImageProcessor.from_pretrained(
            "openai/clip-vit-large-patch14"
        )
        self.clip_vision_model = CLIPVisionModelWithProjection.from_pretrained(
            "openai/clip-vit-large-patch14"
        ).to(self.device).to(dtype=torch.float16)

        self.image_proj = ImageProjSD15().to(self.device).to(dtype=torch.float16)

        h94_path = os.path.join(
            os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
            "checkpoints", "models", "ip-adapter_sd15.bin",
        )
        if os.path.exists(h94_path):
            h94_sd = torch.load(h94_path, map_location="cpu")
            self.image_proj.load_h94_weights(h94_sd["image_proj"])
            self._h94_ip_layers = h94_sd["ip_adapter"]
            self._faceid_ip_layers = None
            print("[Stage2] Loaded h94/IP-Adapter SD1.5 pretrained weights")
        else:
            self._h94_ip_layers = None
            self._faceid_ip_layers = None
            print("[Stage2] WARNING: h94/IP-Adapter weights not found, identity injection will be random")

        self.identity_scale = s2_cfg.get("identity_scale", 0.8)
        self.ip_processor = IPAttnProcessor3D(
            hidden_size=768, cross_attention_dim=768,
            scale=self.identity_scale,
            num_tokens=self.num_face_tokens,
        )

    @torch.no_grad()
    def run(self, face_image_path: str, latents_dir: str, seed: int = None) -> dict:
        """Run Stage 2 identity refinement.

        Args:
            face_image_path: path to the identity face image
            latents_dir: directory containing Stage 1 saved latents
            seed: random seed

        Returns:
            dict with keys: final_video_path, latents_path, metrics
        """
        cfg = self.config["stage1"]
        stage2_cfg = self.config.get("stage2", {})
        output_cfg = cfg.get("output", {})

        basedir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        final_video_dir = os.path.join(basedir, output_cfg.get("final_video_dir", "data/outputs/stage2_final/"))
        os.makedirs(final_video_dir, exist_ok=True)

        stop_step = cfg.get("stop_step", 6)
        num_inference_steps = cfg.get("num_inference_steps", 25)
        video_length = cfg.get("video_length", 16)
        fps = cfg.get("fps", 16)

        if seed is not None:
            torch.manual_seed(seed)

        # Load Stage 1 latents
        latents = load_latents(stop_step, latents_dir).to(self.device).to(dtype=torch.float16)

        # Encode face image: FaceID (ArcFace) or CLIP
        from PIL import Image
        face_image = Image.open(face_image_path).convert("RGB")
        face_bbox = None
        if self.use_faceid:
            face_ip_tokens, face_bbox = self._encode_face_arcface(face_image)

        # Detect actual face position from Stage 1 coarse output for accurate
        # spatial masking (replaces template guess with real face coordinates)
        detected_bbox = self._detect_face_in_latent(latents)
        if detected_bbox is not None:
            print(f"[Stage2] Detected face in Stage 1 output: bbox={detected_bbox}")
            face_bbox = detected_bbox
        elif face_bbox is not None:
            print(f"[Stage2] Using template mask: bbox={face_bbox}")
        else:
            face_ip_tokens = self._encode_face_clip(face_image)

        ip_tokens = face_ip_tokens

        # Encode prompt
        prompt = cfg.get("prompt", "a person")
        negative_prompt = cfg.get("negative_prompt", "")
        s2_guidance_scale = stage2_cfg.get("guidance_scale", 3.0)
        do_classifier_free_guidance = s2_guidance_scale > 1.0

        text_embeddings = self.pipeline._encode_prompt(
            [prompt], self.device, 1, do_classifier_free_guidance, [negative_prompt] if negative_prompt else None,
        )

        # Set up scheduler to resume from stop_step
        self.pipeline.scheduler.set_timesteps(num_inference_steps, device=self.device)
        timesteps = self.pipeline.scheduler.timesteps
        resume_timesteps = timesteps[stop_step:]

        # Register IP-Adapter wrappers
        saved_processors = inject_ip_processor(self.pipeline.unet, self.ip_processor)

        # Load face identity IP weights
        if self.use_faceid and self._faceid_ip_layers is not None:
            loaded = load_ip_layers_into_wrappers(self.pipeline.unet, self._faceid_ip_layers)
            print(f"[Stage2] Loaded {loaded} FaceID IP layer weights")
            if face_bbox is not None:
                masked = set_face_mask_on_wrappers(self.pipeline.unet, face_bbox)
                print(f"[Stage2] Set face spatial mask on {masked} wrappers (bbox={face_bbox})")
        elif not self.use_faceid and self._h94_ip_layers is not None:
            loaded = load_ip_layers_into_wrappers(self.pipeline.unet, self._h94_ip_layers)
            print(f"[Stage2] Loaded {loaded} IP layer weights from h94 checkpoint")

        # Extract identity embedding from the face image for adaptive loss
        identity_embedding = self._extract_identity_embedding(face_image_path)
        if identity_embedding is None:
            print("[Stage2] WARNING: No face detected in identity image, skipping adaptive loss")

        # Adaptive face loss setup
        use_adaptive_loss = stage2_cfg.get("use_adaptive_loss", False)
        face_weight = stage2_cfg.get("face_weight", 5.0)
        bg_weight = stage2_cfg.get("background_weight", 0.1)
        opt_steps = stage2_cfg.get("optimization_steps", 5)
        opt_lr = stage2_cfg.get("learning_rate", 0.01)

        adaptive_loss = AdaptiveFaceLoss(
            self.pipeline.vae, self.face_detector, face_weight=face_weight, bg_weight=bg_weight,
        ) if identity_embedding is not None else None

        extra_step_kwargs = self.pipeline.prepare_extra_step_kwargs(
            torch.Generator(device=self.device).manual_seed(torch.initial_seed()), 0.0
        )

        # Duplicate IP tokens for CFG (uncond + cond)
        ip_tokens_cfg = torch.cat([ip_tokens] * 2) if do_classifier_free_guidance else ip_tokens

        # Resume denoising
        import math as _math
        total_steps = len(resume_timesteps)
        max_face_scale = float(stage2_cfg.get("faceid_scale", 2.0))
        use_schedule = stage2_cfg.get("faceid_scale_schedule", True)
        schedule_min_ratio = float(stage2_cfg.get("faceid_scale_min_ratio", 0.25))
        print(f"[Stage2] Resuming denoising: {total_steps} steps remaining (step {stop_step+1}-{num_inference_steps})")
        if use_schedule:
            print(f"[Stage2] Face scale schedule: {schedule_min_ratio:.2f}→1.00 cosine ramp, max={max_face_scale:.1f}")
        t_start = time.time()
        for i, t in enumerate(resume_timesteps):
            t0 = time.time()

            # Cosine schedule: ramp face_scale from low (preserve structure) to high (inject identity)
            if use_schedule:
                progress = i / max(total_steps - 1, 1)
                multiplier = schedule_min_ratio + (1.0 - schedule_min_ratio) * 0.5 * (1.0 - _math.cos(progress * _math.pi))
                step_scale = max_face_scale * multiplier
                update_face_scale_on_wrappers(self.pipeline.unet, step_scale)

            latent_model_input = torch.cat([latents] * 2) if do_classifier_free_guidance else latents
            latent_model_input = self.pipeline.scheduler.scale_model_input(latent_model_input, t)

            # Token layout: [text(77) | face(4)]
            encoder_hidden_states = torch.cat([text_embeddings, ip_tokens_cfg], dim=1)

            noise_pred = self.pipeline.unet(
                latent_model_input, t,
                encoder_hidden_states=encoder_hidden_states,
            ).sample.to(dtype=latents.dtype)
            t_unet = time.time()

            if do_classifier_free_guidance:
                noise_pred_uncond, noise_pred_text = noise_pred.chunk(2)
                noise_pred = noise_pred_uncond + s2_guidance_scale * (noise_pred_text - noise_pred_uncond)

            latents = self.pipeline.scheduler.step(noise_pred, t, latents, **extra_step_kwargs).prev_sample
            t_step = time.time()

            # Adaptive face loss optimization (optional, only if face detected)
            if use_adaptive_loss and identity_embedding is not None and opt_steps > 0:
                latents = self._apply_adaptive_optimization(
                    latents, identity_embedding, adaptive_loss, opt_steps, opt_lr
                )

            if (i + 1) % 3 == 0 or i == total_steps - 1 or i == 0:
                elapsed = t_step - t_start
                eta = (elapsed / (i + 1)) * (total_steps - i - 1) if i < total_steps - 1 else 0
                scale_info = f"FS={step_scale:.2f} " if use_schedule else ""
                print(f"[Stage2] Step {stop_step + i + 1}/{num_inference_steps} | "
                      f"{scale_info}"
                      f"UNet={t_unet - t0:.1f}s Scheduler={t_step - t_unet:.1f}s "
                      f"Total={t_step - t0:.1f}s | Elapsed={elapsed:.0f}s ETA={eta:.0f}s")

        # Restore original attention layers
        restore_ip_processor(self.pipeline.unet, saved_processors)

        # Post-denoising face refinement (experimental — disabled by default)
        if stage2_cfg.get("use_arcface_refinement", False) and identity_embedding is not None:
            arcface_steps = stage2_cfg.get("arcface_steps", 10)
            arcface_lr = stage2_cfg.get("arcface_lr", 0.02)
            arcface_id_weight = stage2_cfg.get("arcface_identity_weight", 0.5)
            print(f"[Stage2] Running face refinement: {arcface_steps} steps...")
            latents_backup = latents.clone()
            try:
                latents = self._apply_arcface_refinement(
                    latents, identity_embedding, arcface_steps, arcface_lr, arcface_id_weight,
                )
                if torch.isnan(latents).any():
                    print("[Stage2] WARNING: Refinement produced NaN, using unrefined latents")
                    latents = latents_backup
            except Exception as e:
                print(f"[Stage2] WARNING: Refinement failed ({e}), using unrefined latents")
                latents = latents_backup

        # Save refined latents
        refined_latents_path = save_latents(latents, stop_step, latents_dir.replace("latents", "latents_refined"))

        # Decode final video
        print("[Stage2] Denoising done. Decoding video...")
        final_video = latents_to_video(latents, self.pipeline.vae)
        final_video_path = os.path.join(final_video_dir, f"stage2_final_{datetime.now().strftime('%Y%m%d_%H%M%S')}.mp4")
        save_video_frames(final_video, final_video_path, fps=fps)

        # Frame interpolation: extend video length without UNet degradation
        interp_cfg = stage2_cfg.get("interpolation", {})
        interp_target = interp_cfg.get("target_frames", 0) if interp_cfg else 0
        if interp_target > 0 and final_video.shape[2] < interp_target:
            interpolator = FrameInterpolator(device=str(self.device))
            interp_video = interpolator.interpolate(final_video, interp_target, fps=fps)
            interp_fps = int(fps * interp_target / final_video.shape[2])
            interp_path = final_video_path.replace(".mp4", f"_interp{interp_target}f.mp4")
            save_video_frames(interp_video, interp_path, fps=interp_fps)
            print(f"[Stage2] Interpolated video saved: {interp_path} ({interp_target} frames @ {interp_fps}fps)")
            final_video_path = interp_path  # return interpolated version as default

        return {
            "final_video_path": final_video_path,
            "latents_path": refined_latents_path,
            "config": cfg,
            "seed": seed,
        }

    def _extract_identity_embedding(self, face_image_path: str) -> np.ndarray:
        """Extract ArcFace identity embedding from a face image."""
        from PIL import Image as _PILImage
        pil_img = _PILImage.open(face_image_path).convert("RGB")
        img = cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)
        if img is None:
            raise FileNotFoundError(f"Cannot read image: {face_image_path}")

        face = self.face_detector.get_largest_face(img)
        if face is None:
            return None

        return face["embedding"]

    def _detect_face_in_latent(self, latents: torch.Tensor):
        """VAE-decode first frame and detect face position for accurate spatial mask.

        Uses the Stage 1 coarse latent to find where the face actually is in
        the generated video, replacing the template-guess approach.
        """
        try:
            first_latent = latents[:, :, 0, :, :].float()  # (1, 4, H, W)
            first_latent = 1.0 / 0.18215 * first_latent
            frame = self.pipeline.vae.decode(first_latent.to(self.pipeline.vae.dtype)).sample
            frame = (frame / 2.0 + 0.5).clamp(0, 1)
            frame_np = (frame[0].permute(1, 2, 0).cpu().float().numpy() * 255).astype(np.uint8)
            frame_bgr = cv2.cvtColor(frame_np, cv2.COLOR_RGB2BGR)

            face = self.face_detector.get_largest_face(frame_bgr)
            if face is None:
                return None

            h, w = frame_bgr.shape[:2]
            x1, y1, x2, y2 = face["bbox"]
            pad_w = (x2 - x1) * 0.30
            pad_h = (y2 - y1) * 0.30
            x1 = max(0, x1 - pad_w)
            y1 = max(0, y1 - pad_h)
            x2 = min(w, x2 + pad_w)
            y2 = min(h, y2 + pad_h)
            return (x1 / w, y1 / h, x2 / w, y2 / h)
        except Exception as e:
            print(f"[Stage2] Face detection on Stage 1 output failed: {e}")
            return None

    def _encode_face_arcface(self, face_image: "Image.Image") -> tuple:
        """Encode face image via ArcFace + MLPProjModel → 4 IP tokens.

        Args:
            face_image: PIL RGB image

        Returns:
            (ip_tokens, bbox) where ip_tokens is (1, 4, 768) float16 and
            bbox is (x1, y1, x2, y2) normalized [0,1] or None.
        """
        img_np = cv2.cvtColor(np.array(face_image), cv2.COLOR_RGB2BGR)
        face = self.face_detector.get_largest_face(img_np)
        if face is None:
            raise ValueError("No face detected in the reference image — FaceID requires a clear face photo")
        face_embedding = face["embedding"]  # numpy (512,)
        face_embedding_tensor = torch.from_numpy(
            face_embedding.astype(np.float32)
        ).unsqueeze(0).to(self.device).to(dtype=torch.float16)
        ip_tokens = self.faceid_proj(face_embedding_tensor)

        # Normalize bbox to [0,1] for spatial masking at any UNet resolution
        h, w = img_np.shape[:2]
        x1, y1, x2, y2 = face["bbox"]
        pad_w = (x2 - x1) * 0.30
        pad_h = (y2 - y1) * 0.30
        x1 = max(0, x1 - pad_w)
        y1 = max(0, y1 - pad_h)
        x2 = min(w, x2 + pad_w)
        y2 = min(h, y2 + pad_h)
        bbox = (x1 / w, y1 / h, x2 / w, y2 / h)

        # When reference is a close-up portrait (bbox > 50% of image),
        # the normalized bbox maps to almost the entire generated frame,
        # causing FaceID to be applied globally → blur. Use a template
        # mask instead: face is typically in the upper-center ~25% of
        # generated frames (AnimateDiff tends to produce full-body shots).
        bbox_area = (bbox[2] - bbox[0]) * (bbox[3] - bbox[1])
        if bbox_area > 0.50:
            bbox = (0.35, 0.05, 0.65, 0.38)
            print(f"[Stage2] Reference is close-up (bbox area={bbox_area:.2f}), "
                  f"using template face mask {bbox} for generated frames")

        return ip_tokens, bbox

    def _encode_face_clip(self, face_image: "Image.Image") -> torch.Tensor:
        """Encode face image via CLIP ViT-L/14 + ImageProjSD15 → 4 IP tokens.

        Args:
            face_image: PIL RGB image

        Returns:
            (1, 4, 768) float16 tensor of IP tokens
        """
        clip_inputs = self.clip_image_processor(images=face_image, return_tensors="pt")
        clip_inputs = {k: v.to(self.device) for k, v in clip_inputs.items()}
        clip_features_full = self.clip_vision_model.vision_model(
            pixel_values=clip_inputs["pixel_values"]
        ).last_hidden_state  # (1, 257, 1024)
        return self.image_proj(clip_features_full.to(dtype=torch.float16))

    def _apply_arcface_refinement(
        self, latents, identity_embedding, steps, lr, identity_weight,
    ) -> torch.Tensor:
        """Post-denoising face-region-preserving latent refinement.

        Runs in float32 with gradient clipping to avoid fp16 NaN.
        Loss = face-weighted MSE (face weight 5x, background 0.05x).
        """
        latents_opt = latents.detach().clone().float()
        original_latents = latents.detach().clone().float()

        latents_opt = latents_opt + torch.randn_like(latents_opt) * 0.001
        latents_opt = latents_opt.detach().requires_grad_(True)

        face_loss_fn = AdaptiveFaceLoss(
            self.pipeline.vae, self.face_detector,
            face_weight=5.0, bg_weight=0.05,
        )
        optimizer = torch.optim.Adam([latents_opt], lr=lr)

        for step_i in range(steps):
            optimizer.zero_grad()
            face_loss = face_loss_fn(latents_opt, original_latents)
            loss = face_loss

            if loss.requires_grad and torch.isfinite(loss):
                loss.backward()
                torch.nn.utils.clip_grad_norm_([latents_opt], max_norm=1.0)
                optimizer.step()
            else:
                print(f"  [ArcFace] Aborting at step {step_i + 1}: loss not finite")
                break

            if (step_i + 1) % 5 == 0 or step_i == 0:
                print(f"  [ArcFace] Step {step_i + 1}/{steps} | loss={loss.item():.6f}")

        print(f"  [ArcFace] Done: loss={loss.item():.6f}")
        return latents_opt.detach().to(latents.dtype)

    def _apply_adaptive_optimization(
        self, latents, identity_embedding, adaptive_loss_fn, opt_steps, lr
    ) -> torch.Tensor:
        """Run adaptive face loss optimization on latents."""
        latents_opt = latents.detach().clone()
        original_latents = latents.detach().clone()

        # Small noise to break symmetry when latents_opt == original_latents
        latents_opt = latents_opt + torch.randn_like(latents_opt) * 0.001
        latents_opt = latents_opt.detach().requires_grad_(True)

        optimizer = torch.optim.Adam([latents_opt], lr=lr)

        for _ in range(opt_steps):
            optimizer.zero_grad()
            recon_loss = adaptive_loss_fn(latents_opt, original_latents)
            id_loss = compute_identity_loss(
                latents_opt, self.pipeline.vae, self.face_detector,
                identity_embedding, identity_weight=0.1,
            )
            loss = recon_loss + id_loss

            if loss.requires_grad:
                loss.backward()
                optimizer.step()
                with torch.no_grad():
                    latents_opt.clamp_(original_latents.min().item(), original_latents.max().item())

        return latents_opt.detach()
