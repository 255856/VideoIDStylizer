"""h94/IP-Adapter SD1.5 image projection and IP-layer weight loading.

Replaces the untrained ResamplerSD15 with h94's trained CLIP-based image encoder
and loads the trained to_k_ip/to_v_ip weights into IPCrossAttention3D wrappers.
"""

import torch
import torch.nn as nn


class ImageProjSD15(nn.Module):
    """h94/IP-Adapter image projection for SD1.5.

    Encodes a CLIP image feature (257, 1024) into 4 IP tokens (4, 768)
    using a trained linear projection + LayerNorm.

    This is much simpler than the ResamplerSD15 and has pretrained weights.
    """

    def __init__(self):
        super().__init__()
        self.proj = nn.Linear(1024, 3072)  # 1024 → 4×768
        self.norm = nn.LayerNorm(768)

    def forward(self, clip_image_features):
        """clip_image_features: (B, 257, 1024) from CLIP penultimate layer → (B, 4, 768) IP tokens"""
        x = clip_image_features  # (B, 257, 1024)
        x = self.proj(x)  # (B, 257, 3072)
        x = x.reshape(x.shape[0], -1, 4, 768).sum(dim=1)  # pool over spatial: (B, 4, 768)
        x = self.norm(x)
        return x

    def load_h94_weights(self, state_dict):
        """Load weights from h94/IP-Adapter image_proj state dict."""
        self.proj.weight.data.copy_(state_dict["proj.weight"])
        self.proj.bias.data.copy_(state_dict["proj.bias"])
        self.norm.weight.data.copy_(state_dict["norm.weight"])
        self.norm.bias.data.copy_(state_dict["norm.bias"])


def load_ip_layers_into_wrappers(unet, ip_adapter_state_dict):
    """Load trained to_k_ip/to_v_ip weights from h94/IP-Adapter into the UNet's
    IPCrossAttention3D wrappers.

    Maps h94's 1-indexed flat numbering to the UNet's hierarchical attn2 layers.

    h94's numbering: 1, 3, 5, 7, ... 29, 31 (odd numbers, 1-indexed)
    Maps to our layer index: (h94_num - 1) // 2
    """
    from models.ip_cross_attention import IPCrossAttention3D

    # Collect all attn2 wrappers in order
    all_attn2 = []
    _collect_attn2_recursive(unet, all_attn2)

    # Determine device and dtype from the UNet
    unet_device = next(unet.parameters()).device
    unet_dtype = next(unet.parameters()).dtype

    loaded = 0
    for layer_idx, attn2 in enumerate(all_attn2):
        if not isinstance(attn2, IPCrossAttention3D):
            continue
        h94_key_idx = layer_idx * 2 + 1  # h94 uses odd numbers 1, 3, 5...
        k_name = f"{h94_key_idx}.to_k_ip.weight"
        v_name = f"{h94_key_idx}.to_v_ip.weight"

        if k_name in ip_adapter_state_dict and v_name in ip_adapter_state_dict:
            # Move wrapper layers to UNet device/dtype and copy h94 weights
            attn2.to_k_ip = attn2.to_k_ip.to(device=unet_device, dtype=unet_dtype)
            attn2.to_v_ip = attn2.to_v_ip.to(device=unet_device, dtype=unet_dtype)
            attn2.to_k_ip.weight.data.copy_(ip_adapter_state_dict[k_name].to(dtype=unet_dtype))
            attn2.to_v_ip.weight.data.copy_(ip_adapter_state_dict[v_name].to(dtype=unet_dtype))
            loaded += 1

    return loaded


def _collect_attn2_recursive(module, result):
    """Walk module tree and collect all attn2 references in order."""
    for name, child in module.named_children():
        if name == "attn2":
            result.append(child)
        elif name == "attentions":
            for attn_block in child:
                for tb in attn_block.transformer_blocks:
                    if hasattr(tb, "attn2") and tb.attn2 is not None:
                        result.append(tb.attn2)
        else:
            _collect_attn2_recursive(child, result)
