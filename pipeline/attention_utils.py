"""Attention processor utilities for the 3D UNet.

For UNet3DConditionModel (AnimateDiff), IP-Adapter decoupled cross-attention
is injected via IPCrossAttention3D wrappers on the attn2 layers.
For standard diffusers UNet2DConditionModel, the attn_processors API is used.
"""

from models.ip_cross_attention import IPCrossAttention3D, inject_ip_into_unet3d, restore_attn2


def has_attn_processors(unet):
    return hasattr(unet, "attn_processors")


def save_original_processors(unet):
    if has_attn_processors(unet):
        return {name: proc for name, proc in unet.attn_processors.items()}
    return {}


def restore_processors(unet, saved_processors):
    if saved_processors and has_attn_processors(unet):
        unet.set_attn_processor(saved_processors)


def inject_ip_processor(unet, ip_processor, target_layers=None):
    """Inject IP-Adapter processor for 2D UNet, or wrap attn2 for 3D UNet.

    For UNet3DConditionModel, wraps all cross-attention (attn2) layers with
    IPCrossAttention3D. Returns the replaced layers list for later restoration.
    For UNet2DConditionModel, uses the standard attn_processors API.
    """
    if not has_attn_processors(unet):
        # 3D UNet: monkey-patch attn2 layers
        return inject_ip_into_unet3d(
            unet,
            num_face_tokens=ip_processor.num_tokens if hasattr(ip_processor, "num_tokens") else 4,
            face_scale=ip_processor.scale if hasattr(ip_processor, "scale") else 1.0,
        )

    # 2D UNet: standard attn_processors API
    saved = save_original_processors(unet)
    for name in unet.attn_processors:
        cls_name = unet.attn_processors[name].__class__.__name__
        if "AttnProcessor" in cls_name and "IP" not in cls_name:
            if target_layers is None or any(t in name for t in target_layers):
                unet.attn_processors[name] = ip_processor
    unet.set_attn_processor(unet.attn_processors)
    return saved


def restore_ip_processor(unet, saved):
    """Restore original attn2 layers (3D) or attn_processors (2D)."""
    if isinstance(saved, list):
        restore_attn2(unet, saved)
    elif isinstance(saved, dict) and saved:
        restore_processors(unet, saved)
