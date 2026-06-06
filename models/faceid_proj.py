"""IP-Adapter-FaceID: ArcFace-based face identity projection.

Replaces CLIP-based IP-Adapter with ArcFace (insightface) identity embeddings.
ArcFace encodes pure face identity (512-dim), unlike CLIP which encodes the
entire image including background, lighting, and pose.

Architecture (h94/IP-Adapter-FaceID):
  Face image → insightface/ArcFace → 512-dim identity embedding
  → MLPProjModel (Linear+GELU+Linear+LayerNorm) → 4 × 768 IP tokens
  → UNet cross-attention via to_k_ip/to_v_ip (same decoupled attention as general IP-Adapter)
"""

import torch
import torch.nn as nn


class MLPProjModel(nn.Module):
    """FaceID projection: ArcFace 512-dim → 4 × 768 IP tokens.

    Equivalent to h94's ImageProjModel in ip-adapter-faceid_sd15.bin.
    Uses the same Sequential naming (proj.0, proj.2, norm) as the checkpoint
    so load_state_dict works directly with sd["image_proj"].
    """

    def __init__(self):
        super().__init__()
        self.proj = nn.Sequential(
            nn.Linear(512, 1024),
            nn.GELU(),
            nn.Linear(1024, 768 * 4),  # 3072 = 4 tokens × 768 dims
        )
        self.norm = nn.LayerNorm(768)

    def forward(self, face_id_embeds):
        """Project ArcFace embedding to IP tokens.

        Args:
            face_id_embeds: (B, 512) float tensor, ArcFace identity embedding.
                            Should be unit-normalized (as output by insightface).

        Returns:
            (B, 4, 768) IP tokens for cross-attention injection.
        """
        x = self.proj(face_id_embeds)  # (B, 3072)
        x = x.reshape(x.shape[0], 4, 768)
        x = self.norm(x)
        return x


def extract_faceid_ip_layers(ip_adapter_state: dict) -> dict:
    """Extract to_k_ip/to_v_ip weights from FaceID checkpoint's ip_adapter dict.

    The FaceID ip_adapter dict contains both LoRA weights and to_k_ip/to_v_ip.
    We only need the to_k_ip/to_v_ip for IP token cross-attention.

    The keys use the same 1-indexed odd-numbered format as the general IP-Adapter:
      1.to_k_ip.weight, 1.to_v_ip.weight, 3.to_k_ip.weight, ..., 31.to_v_ip.weight

    The LoRA keys (to_q_lora, to_k_lora, to_v_lora, to_out_lora) are filtered out.
    """
    ip_layers = {}
    for key, value in ip_adapter_state.items():
        if "to_k_ip" in key or "to_v_ip" in key:
            ip_layers[key] = value
    return ip_layers


def load_faceid_checkpoint(checkpoint_path: str) -> dict:
    """Load FaceID checkpoint and return structured components.

    Returns:
        dict with keys:
          - "image_proj": state dict for MLPProjModel
          - "ip_layers": state dict for IPCrossAttention3D wrappers (to_k_ip/to_v_ip only)
          - "lora": state dict for optional LoRA weights (to_q_lora, to_k_lora, etc.)
          - "full": the complete raw state dict
    """
    sd = torch.load(checkpoint_path, map_location="cpu")

    image_proj_state = sd.get("image_proj", {})
    ip_adapter_state = sd.get("ip_adapter", {})

    ip_layers_state = extract_faceid_ip_layers(ip_adapter_state)
    lora_state = {k: v for k, v in ip_adapter_state.items() if "lora" in k}

    return {
        "image_proj": image_proj_state,
        "ip_layers": ip_layers_state,
        "lora": lora_state,
        "full": sd,
    }
