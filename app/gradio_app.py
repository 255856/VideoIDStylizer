"""Gradio Web Interface for VideoIDStylizer.

Provides a three-panel comparison view:
  1. Input (video + face image)
  2. Stage 1 coarse video
  3. Stage 2 final video
Plus TIC/LPIPS metrics display.
"""

import os
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
import sys
import argparse
import tempfile

_project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, _project_root)

import yaml
import torch
import numpy as np
import cv2
import gradio as gr
from datetime import datetime
from PIL import Image

from app.utils import save_uploaded_file, read_video_frames
from pipeline.stage1_animate import Stage1Animator
from pipeline.stage2_identity import Stage2IdentityRefiner
from metrics.tic import TICCalculator
from metrics.lpips_wrapper import LPIPSCalculator


def load_config(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def merge_configs(*configs: dict) -> dict:
    merged = {}
    for c in configs:
        for k, v in c.items():
            if isinstance(v, dict) and k in merged and isinstance(merged[k], dict):
                merged[k] = {**merged[k], **v}
            else:
                merged[k] = v
    return merged


class VideoIDStylizerApp:
    def __init__(self, device="cuda"):
        if device == "cuda" and not torch.cuda.is_available():
            print("[App] CUDA not available, falling back to CPU")
            device = "cpu"
        self.device = device

        self.config = load_config(os.path.join(_project_root, "configs", "base_config.yaml"))
        self.config = merge_configs(
            self.config,
            load_config(os.path.join(_project_root, "configs", "stage1_animate.yaml")),
            load_config(os.path.join(_project_root, "configs", "stage2_identity.yaml")),
        )

        self._tic_calc = None
        self._lpips_calc = None

    @property
    def tic_calc(self):
        if self._tic_calc is None:
            print("[App] Loading TIC calculator (insightface)...")
            self._tic_calc = TICCalculator(device=self.device)
        return self._tic_calc

    @property
    def lpips_calc(self):
        if self._lpips_calc is None:
            print("[App] Loading LPIPS calculator...")
            self._lpips_calc = LPIPSCalculator(device=self.device)
        return self._lpips_calc

    def run_full_pipeline(
        self,
        face_image,
        prompt,
        negative_prompt,
        seed,
        num_inference_steps,
        guidance_scale,
        stop_step,
        identity_scale,
        face_weight,
        use_adaptive_loss,
        video_length,
        fps,
        stage2_guidance_scale,
        use_arcface_refinement,
        arcface_steps,
        arcface_lr,
        use_faceid,
        faceid_scale,
        dreambooth_model,
        interpolation_target,
    ):
        """Run the full two-stage pipeline: coarse animation + identity refinement."""
        self.config["stage1"]["prompt"] = prompt
        self.config["stage1"]["negative_prompt"] = negative_prompt
        self.config["stage1"]["seed"] = int(seed)
        self.config["stage1"]["num_inference_steps"] = int(num_inference_steps)
        self.config["stage1"]["guidance_scale"] = float(guidance_scale)
        self.config["stage1"]["stop_step"] = int(stop_step)
        self.config["stage1"]["video_length"] = int(video_length)
        self.config["stage1"]["fps"] = int(fps)
        self.config["stage1"]["dreambooth_model"] = dreambooth_model
        self.config["stage2"]["identity_scale"] = float(identity_scale)
        self.config["stage2"]["face_weight"] = float(face_weight)
        self.config["stage2"]["use_adaptive_loss"] = bool(use_adaptive_loss)
        self.config["stage2"]["guidance_scale"] = float(stage2_guidance_scale)
        self.config["stage2"]["use_arcface_refinement"] = bool(use_arcface_refinement)
        self.config["stage2"]["arcface_steps"] = int(arcface_steps)
        self.config["stage2"]["arcface_lr"] = float(arcface_lr)
        self.config["stage2"]["use_faceid"] = bool(use_faceid)
        self.config["stage2"]["faceid_scale"] = float(faceid_scale)
        self.config["stage2"]["interpolation"] = {"target_frames": int(interpolation_target)}

        stage1 = None
        stage2 = None
        try:
            # Stage 1: Coarse animation
            stage1 = Stage1Animator(self.config, device=self.device)
            result_s1 = stage1.run(seed=int(seed))

            s1_video = result_s1["coarse_video_path"]
            latents_dir = os.path.dirname(result_s1["latents_path"])

            # Stage 2: Identity injection
            if face_image is not None:
                stage2 = Stage2IdentityRefiner(self.config, device=self.device, pipeline=stage1.pipeline)
                result_s2 = stage2.run(
                    face_image_path=face_image,
                    latents_dir=latents_dir,
                    seed=int(seed),
                )
                final_video = result_s2["final_video_path"]
            else:
                final_video = s1_video
                result_s2 = None

            # Compute metrics
            tic_s1 = self.tic_calc.calculate(s1_video)
            s2_tic = ""
            if result_s2 is not None:
                tic_s2 = self.tic_calc.calculate(final_video)
                s2_tic = f"""
            **Stage 2 — Identity Refinement (IP-Adapter)**
            **TIC Mean:** {tic_s2['tic_mean']:.4f} | **Std:** {tic_s2['tic_std']:.4f}
            Valid frames: {tic_s2['valid_frames']}/{tic_s2['total_frames']}
            """

            metrics_text = f"""
            **Stage 1 — Coarse Animation (AnimateDiff)**
            **TIC Mean:** {tic_s1['tic_mean']:.4f} | **Std:** {tic_s1['tic_std']:.4f}
            Valid frames: {tic_s1['valid_frames']}/{tic_s1['total_frames']}
            {s2_tic}
            """

            return final_video, metrics_text, "Complete."

        except Exception as e:
            import traceback
            traceback.print_exc()
            return None, f"Error: {str(e)}", "Failed"
        finally:
            del stage1
            del stage2
            torch.cuda.empty_cache()


def create_ui():
    app = VideoIDStylizerApp()

    # Scan available DreamBooth models
    import glob as _glob
    db_dir = os.path.join(_project_root, "third_party", "AnimateDiff", "models", "DreamBooth_LoRA")
    db_models = _glob.glob(os.path.join(db_dir, "*.safetensors"))
    db_choices = [os.path.basename(m) for m in db_models] if db_models else ["realisticVisionV60B1_v51VAE.safetensors"]
    default_db = db_choices[0] if db_choices else ""

    with gr.Blocks(title="VideoIDStylizer", css="""
        .comparison-panel { margin: 10px; }
        .metrics-box { font-family: monospace; }
    """) as demo:

        gr.Markdown("""
        # VideoIDStylizer: Text-to-Video Animation with Identity Injection

        **Stage 1:** Generate temporally consistent animated video using AnimateDiff.
        **Stage 2:** Inject identity from a face image using IP-Adapter.

        [AnimateDiff](https://github.com/guoyww/animatediff/) | [IP-Adapter](https://github.com/tencent-ailab/IP-Adapter)
        """)

        with gr.Row():
            with gr.Column(scale=1):
                gr.Markdown("### Inputs")

                face_image = gr.Image(label="Identity Face Image", type="filepath")

                prompt = gr.Textbox(
                    label="Prompt",
                    value="b&w photo of 42 y.o man in black clothes, bald, face, half body, body, high detailed skin, skin pores, coastline, overcast weather, wind, waves, 8k uhd, dslr, soft lighting, high quality, film grain, Fujifilm XT3",
                    lines=3,
                )
                negative_prompt = gr.Textbox(
                    label="Negative Prompt",
                    value="semi-realistic, cgi, 3d, render, sketch, cartoon, drawing, anime, worst quality, low quality, deformed, blurry, bad anatomy",
                    lines=2,
                )

                dreambooth_model = gr.Dropdown(
                    label="DreamBooth Model (character style)",
                    choices=db_choices, value=default_db,
                )

                with gr.Row():
                    seed = gr.Number(label="Seed (-1 for random)", value=42, precision=0)
                    num_inference_steps = gr.Slider(label="Inference Steps", minimum=10, maximum=50, value=25, step=1)

                with gr.Row():
                    video_length = gr.Slider(label="Video Length (frames)", minimum=4, maximum=16, value=8, step=4,
                                             info="Generate few frames (8), interpolate to many (24)")
                    fps = gr.Slider(label="FPS", minimum=4, maximum=30, value=8, step=1,
                                    info="Frames per second for output video")

                guidance_scale = gr.Slider(label="CFG Scale", minimum=1.0, maximum=15.0, value=5.0, step=0.5)
                stop_step = gr.Slider(label="Stop Step", minimum=4, maximum=18, value=6, step=1,
                                      info="Lower = Stage 2 gets more steps (19 vs current) = stronger identity")

                gr.Markdown("### Frame Interpolation (extend video length)")
                interpolation_target = gr.Slider(label="Interpolation Target Frames", minimum=0, maximum=48, value=24, step=8,
                                                  info="0=disabled. Generate 8→interpolate to 24 (3x). Better quality than generating 24 directly")
                identity_scale = gr.Slider(label="Identity Scale", minimum=0.0, maximum=2.0, value=1.0, step=0.1,
                                          info="IP-Adapter cross-attention weight")
                stage2_guidance_scale = gr.Slider(label="Stage 2 CFG Scale", minimum=1.0, maximum=10.0, value=3.0, step=0.5,
                                                  info="Lower = IP-Adapter has more influence (separate from Stage 1 CFG)")

                gr.Markdown("#### FaceID (ArcFace identity encoding)")
                use_faceid = gr.Checkbox(label="Use FaceID (ArcFace)", value=True,
                                         info="ArcFace = pure face identity. Uncheck for CLIP (legacy, whole-image)")
                faceid_scale = gr.Slider(label="FaceID Strength", minimum=0.0, maximum=3.0, value=2.5, step=0.1,
                                         info="Cosine-scheduled + auto face detection mask → safer to go high")

                gr.Markdown("#### Face Refinement (post-denoising)")
                use_arcface_refinement = gr.Checkbox(label="Use Face Refinement", value=False,
                                                     info="Face-region weighted latent optimization after denoising")
                with gr.Row():
                    arcface_steps = gr.Slider(label="Refinement Steps", minimum=5, maximum=30, value=10, step=5,
                                              info="Optimization iterations (fewer = faster)")
                    arcface_lr = gr.Slider(label="Refinement LR", minimum=0.005, maximum=0.05, value=0.02, step=0.005,
                                           info="Learning rate")

                gr.Markdown("#### Per-step Adaptive Loss (very slow)")
                use_adaptive_loss = gr.Checkbox(label="Use Adaptive Face Loss", value=False,
                                                info="Per-step VAE decode + face detection + gradient optimization")
                face_weight = gr.Slider(label="Face Weight", minimum=1.0, maximum=20.0, value=5.0, step=0.5,
                                        info="Weight for face regions vs background")

                generate_btn = gr.Button("Generate", variant="primary", size="lg")

            with gr.Column(scale=2):
                gr.Markdown("### Result")

                stage1_video = gr.Video(label="Generated Video", height=400)

                metrics_display = gr.Markdown(value="Ready to generate.", elem_classes="metrics-box")
                status_text = gr.Textbox(label="Status", value="Idle", interactive=False)

        generate_btn.click(
            fn=app.run_full_pipeline,
            inputs=[
                face_image, prompt, negative_prompt, seed,
                num_inference_steps, guidance_scale, stop_step,
                identity_scale, face_weight, use_adaptive_loss,
                video_length, fps,
                stage2_guidance_scale, use_arcface_refinement, arcface_steps, arcface_lr,
                use_faceid, faceid_scale, dreambooth_model,
                interpolation_target,
            ],
            outputs=[stage1_video, metrics_display, status_text],
        )

    return demo


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--share", action="store_true", help="Share publicly via Gradio")
    parser.add_argument("--port", type=int, default=7860, help="Server port")
    args = parser.parse_args()

    demo = create_ui()
    demo.launch(server_name="127.0.0.1", server_port=args.port, share=args.share)
