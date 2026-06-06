"""IP-Adapter decoupled cross-attention for UNet3DConditionModel.

Monkey-patches the standard CrossAttention (attn2) layers in AnimateDiff's 3D UNet
to support IP-Adapter identity injection.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class IPCrossAttention3D(nn.Module):
    """Wraps a diffusers CrossAttention module to add IP-Adapter decoupled attention.

    Token layout in encoder_hidden_states:
      [text(77) | face(num_face_tokens)]

    Output = text_attn + face_scale * face_ip_out
    """

    def __init__(self, attn, num_face_tokens=4, face_scale=1.0):
        super().__init__()
        self.attn = attn
        self.num_face_tokens = num_face_tokens
        self.num_ip_tokens = num_face_tokens
        self.face_scale = face_scale

        cross_attention_dim = attn.to_k.in_features
        inner_dim = attn.to_k.out_features

        self.to_k_ip = nn.Linear(cross_attention_dim, inner_dim, bias=False)
        self.to_v_ip = nn.Linear(cross_attention_dim, inner_dim, bias=False)
        self.to_k_ip.weight.data.normal_(0, 0.02)
        self.to_v_ip.weight.data.normal_(0, 0.02)

        self._face_bbox = None

    def set_face_mask(self, bbox):
        self._face_bbox = bbox

    def _get_face_mask(self, spatial_h, spatial_w, device, dtype):
        if self._face_bbox is None:
            return None

        x1, y1, x2, y2 = self._face_bbox
        h = torch.arange(spatial_h, device=device, dtype=torch.float32)
        w = torch.arange(spatial_w, device=device, dtype=torch.float32)
        yy, xx = torch.meshgrid(h, w, indexing="ij")
        y_n = yy / spatial_h
        x_n = xx / spatial_w

        cx = (x1 + x2) / 2.0
        cy = (y1 + y2) / 2.0
        sigma_x = max((x2 - x1) * 0.8, 0.10)
        sigma_y = max((y2 - y1) * 0.8, 0.10)

        dx = (x_n - cx) / sigma_x
        dy = (y_n - cy) / sigma_y
        mask = torch.exp(-0.5 * (dx * dx + dy * dy))
        mask = mask.reshape(1, 1, 1, -1).to(dtype)
        return mask

    def _compute_ip_attn(self, q, ip_emb, k_proj, v_proj, batch_size, inner_dim,
                         heads, head_dim, dtype):
        """Compute decoupled IP cross-attention for a set of IP tokens."""
        k_ip = k_proj(ip_emb)
        v_ip = v_proj(ip_emb)
        k_ip = k_ip.view(batch_size, -1, heads, head_dim).transpose(1, 2)
        v_ip = v_ip.view(batch_size, -1, heads, head_dim).transpose(1, 2)

        ip_out = F.scaled_dot_product_attention(
            q, k_ip, v_ip, dropout_p=0.0, is_causal=False,
        )
        ip_out = ip_out.transpose(1, 2).reshape(batch_size, -1, inner_dim)
        ip_out = ip_out.to(dtype)

        for module in self.attn.to_out:
            ip_out = module(ip_out)
        return ip_out

    def forward(self, hidden_states, encoder_hidden_states=None, attention_mask=None, **kwargs):
        if encoder_hidden_states is None:
            return self.attn(hidden_states, encoder_hidden_states, attention_mask, **kwargs)

        total_ip = self.num_ip_tokens
        if total_ip == 0 or encoder_hidden_states.shape[1] <= total_ip:
            return self.attn(hidden_states, encoder_hidden_states, attention_mask, **kwargs)

        # Split: text(77) | face(n_face)
        text_len = encoder_hidden_states.shape[1] - total_ip
        text_emb = encoder_hidden_states[:, :text_len, :]
        face_emb = encoder_hidden_states[:, text_len:, :]

        # Standard text cross-attention
        text_out = self.attn(hidden_states, text_emb, attention_mask, **kwargs)

        batch_size, seq_len, _ = hidden_states.shape
        inner_dim = self.attn.to_k.out_features
        heads = inner_dim // self.attn.sliceable_head_dim
        head_dim = self.attn.sliceable_head_dim

        q = self.attn.to_q(hidden_states)
        q = q.view(batch_size, -1, heads, head_dim).transpose(1, 2)
        q_dtype = q.dtype

        result = text_out

        # Face IP attention (spatially masked)
        face_out = self._compute_ip_attn(
            q, face_emb, self.to_k_ip, self.to_v_ip,
            batch_size, inner_dim, heads, head_dim, q_dtype,
        )
        if self._face_bbox is not None:
            spatial_h = spatial_w = int(seq_len ** 0.5)
            face_mask = self._get_face_mask(spatial_h, spatial_w, face_out.device, face_out.dtype)
            if face_mask is not None:
                face_mask = face_mask.squeeze(1).squeeze(1).unsqueeze(-1)
                face_out = face_out * face_mask
        result = result + self.face_scale * face_out

        return result


def inject_ip_into_unet3d(unet, num_face_tokens=4, face_scale=1.0):
    """Walk the 3D UNet and wrap all attn2 layers with IPCrossAttention3D.

    Returns a list of (block_path, original_attn2) so changes can be reverted.
    """
    unet_device = next(unet.parameters()).device
    unet_dtype = next(unet.parameters()).dtype
    replaced = []

    def _wrap(tb, path):
        wrapper = IPCrossAttention3D(
            tb.attn2,
            num_face_tokens=num_face_tokens,
            face_scale=face_scale,
        )
        wrapper = wrapper.to(device=unet_device, dtype=unet_dtype)
        replaced.append((path, tb.attn2))
        tb.attn2 = wrapper

    if hasattr(unet, "mid_block") and hasattr(unet.mid_block, "attentions"):
        for j, attn_block in enumerate(unet.mid_block.attentions):
            for k, tb in enumerate(attn_block.transformer_blocks):
                if hasattr(tb, "attn2") and tb.attn2 is not None:
                    _wrap(tb, f"mid_block.attentions[{j}].transformer_blocks[{k}]")

    for block_attr in ("down_blocks", "up_blocks"):
        blocks = getattr(unet, block_attr, [])
        for i, block in enumerate(blocks):
            if not hasattr(block, "attentions"):
                continue
            for j, attn_block in enumerate(block.attentions):
                for k, tb in enumerate(attn_block.transformer_blocks):
                    if hasattr(tb, "attn2") and tb.attn2 is not None:
                        _wrap(tb, f"{block_attr}[{i}].attentions[{j}].transformer_blocks[{k}]")

    return replaced


def set_face_mask_on_wrappers(unet, bbox):
    """Walk the UNet and set face_bbox on all IPCrossAttention3D wrappers."""
    count = 0
    for block_attr in ("down_blocks", "up_blocks"):
        blocks = getattr(unet, block_attr, [])
        for block in blocks:
            if hasattr(block, "attentions"):
                for attn_block in block.attentions:
                    for tb in attn_block.transformer_blocks:
                        if isinstance(tb.attn2, IPCrossAttention3D):
                            tb.attn2.set_face_mask(bbox)
                            count += 1
    if hasattr(unet, "mid_block") and hasattr(unet.mid_block, "attentions"):
        for attn_block in unet.mid_block.attentions:
            for tb in attn_block.transformer_blocks:
                if isinstance(tb.attn2, IPCrossAttention3D):
                    tb.attn2.set_face_mask(bbox)
                    count += 1
    return count


def update_face_scale_on_wrappers(unet, scale):
    """Update face_scale on all IPCrossAttention3D wrappers (for per-step scheduling)."""
    count = 0
    for block_attr in ("down_blocks", "up_blocks"):
        blocks = getattr(unet, block_attr, [])
        for block in blocks:
            if hasattr(block, "attentions"):
                for attn_block in block.attentions:
                    for tb in attn_block.transformer_blocks:
                        if isinstance(tb.attn2, IPCrossAttention3D):
                            tb.attn2.face_scale = scale
                            count += 1
    if hasattr(unet, "mid_block") and hasattr(unet.mid_block, "attentions"):
        for attn_block in unet.mid_block.attentions:
            for tb in attn_block.transformer_blocks:
                if isinstance(tb.attn2, IPCrossAttention3D):
                    tb.attn2.face_scale = scale
                    count += 1
    return count


def restore_attn2(unet, replaced):
    """Restore original attn2 layers from the list returned by inject_ip_into_unet3d."""
    for path, original_attn2 in replaced:
        parts = path.split(".")
        obj = unet
        for part in parts:
            if "[" in part:
                name, idx = part.split("[")
                idx = int(idx.rstrip("]"))
                obj = getattr(obj, name)[idx]
            else:
                obj = getattr(obj, part)
        obj.attn2 = original_attn2

    for block_attr in ("down_blocks", "up_blocks"):
        blocks = getattr(unet, block_attr, [])
        for block in blocks:
            if hasattr(block, "attentions"):
                for attn_block in block.attentions:
                    for tb in attn_block.transformer_blocks:
                        if isinstance(tb.attn2, IPCrossAttention3D):
                            tb.attn2 = tb.attn2.attn
    if hasattr(unet, "mid_block") and hasattr(unet.mid_block, "attentions"):
        for attn_block in unet.mid_block.attentions:
            for tb in attn_block.transformer_blocks:
                if isinstance(tb.attn2, IPCrossAttention3D):
                    tb.attn2 = tb.attn2.attn
