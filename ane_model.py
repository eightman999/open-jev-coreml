"""ANE-native 4D (B, C, 1, S) ModernBERT wrapper for Core ML export.

Transfers weights losslessly from a trained JevLite (ModernBERT) checkpoint
into a Core ML / Apple Neural Engine friendly graph:
  - 4D channels-first (B, C, 1, S) layout with Conv2d(1x1) projections
  - 4D channels-first LayerNorm without 3D<->4D transposes
  - Precomputed static RoPE cos/sin buffers (global + local)
  - 1/sqrt(head_dim) attention scaling folded directly into Wq weights
  - Block-local sliding-window attention (block_size=128, half_window=64) for
    the 15/22 local layers (4.3x fewer attention FLOPs, 32x smaller peak SRAM)
  - Split-head global attention for the 7/22 full-attention layers (fits in
    ANE on-chip SRAM per head)

Mathematically identical to JevLite.token_logits() in fp32 (max|err| ~1e-5).
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


def is_modernbert_encoder(model) -> bool:
    """Return True if `model.encoder` is a Hugging Face ModernBertModel."""
    enc = getattr(model, "encoder", None)
    cfg = getattr(enc, "config", None)
    return getattr(cfg, "model_type", None) == "modernbert"


class LayerNormANE(nn.Module):
    """Channels-first LayerNorm operating on [B, C, 1, S]."""

    def __init__(self, weight: torch.Tensor, bias: torch.Tensor | None, eps: float):
        super().__init__()
        self.eps = eps
        self.register_buffer("weight", weight.detach().view(1, -1, 1, 1))
        self.register_buffer(
            "bias", bias.detach().view(1, -1, 1, 1) if bias is not None else None
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        mean = x.mean(dim=1, keepdim=True)
        x_c = x - mean
        var = (x_c * x_c).mean(dim=1, keepdim=True)
        y = x_c * torch.rsqrt(var + self.eps) * self.weight
        if self.bias is not None:
            y = y + self.bias
        return y


def linear_to_conv1x1(
    lin: nn.Linear, scale_slices: list[tuple[slice, float]] | None = None
) -> nn.Conv2d:
    """Convert nn.Linear(in, out) to an equivalent 1x1 Conv2d."""
    w = lin.weight.detach().clone()
    if scale_slices is not None:
        for sl, factor in scale_slices:
            w[sl] *= factor
    conv = nn.Conv2d(
        lin.in_features, lin.out_features, kernel_size=1, bias=(lin.bias is not None)
    )
    conv.weight.data.copy_(w.unsqueeze(-1).unsqueeze(-1))
    if lin.bias is not None:
        conv.bias.data.copy_(lin.bias.detach())
    return conv


class BlockLocalANEModernBertLayer(nn.Module):
    """Single ModernBERT encoder layer in ANE 4D channels-first layout."""

    def __init__(
        self,
        layer: nn.Module,
        num_heads: int,
        head_dim: int,
        is_global: bool,
        seq_len: int,
        half_w: int = 64,
        block_size: int = 128,
    ):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = head_dim
        self.is_global = is_global
        self.seq_len = seq_len
        self.half_w = half_w
        self.block_size = block_size
        self.half_d = head_dim // 2

        if isinstance(layer.attn_norm, nn.LayerNorm):
            self.attn_norm: nn.Module = LayerNormANE(
                layer.attn_norm.weight, layer.attn_norm.bias, layer.attn_norm.eps
            )
        else:
            self.attn_norm = nn.Identity()

        # Fold 1/sqrt(head_dim) directly into Q rows of Wqkv.
        d = num_heads * head_dim
        self.wqkv = linear_to_conv1x1(
            layer.attn.Wqkv, scale_slices=[(slice(0, d), head_dim**-0.5)]
        )
        self.wo = linear_to_conv1x1(layer.attn.Wo)
        self.mlp_norm = LayerNormANE(
            layer.mlp_norm.weight, layer.mlp_norm.bias, layer.mlp_norm.eps
        )
        self.wi = linear_to_conv1x1(layer.mlp.Wi)
        self.mlp_wo = linear_to_conv1x1(layer.mlp.Wo)

    def _apply_rope_4d(
        self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
    ) -> torch.Tensor:
        # x: [B*H, D, S], cos/sin: [1, D, S]
        x1 = x[:, : self.half_d, :]
        x2 = x[:, self.half_d :, :]
        rot = torch.cat((-x2, x1), dim=1)
        return x * cos + rot * sin

    def forward(
        self,
        x: torch.Tensor,
        pad_mask: torch.Tensor,
        pad_mask_bh: torch.Tensor,
        full_sw_mask: torch.Tensor,
        block_sw_masks: list[torch.Tensor],
        cos: torch.Tensor,
        sin: torch.Tensor,
    ) -> torch.Tensor:
        # x: [B, C, 1, S], pad_mask: [B, 1, S], pad_mask_bh: [B*H, 1, S]
        B, C, _, S = x.shape
        H, D = self.num_heads, self.head_dim

        h = self.attn_norm(x)
        qkv = self.wqkv(h)
        q, k, v = qkv.split(C, dim=1)

        # Reshape to [B*H, D, S] (channels-first per head, no transpose needed)
        q = self._apply_rope_4d(q.reshape(B * H, D, S), cos, sin)
        k = self._apply_rope_4d(k.reshape(B * H, D, S), cos, sin)
        v = v.reshape(B * H, D, S)

        if self.is_global:
            # Split-head global attention: keeps each head's [B, S, S] in ANE SRAM
            qh_list = q.reshape(B, H, D, S).unbind(dim=1)
            kh_list = k.reshape(B, H, D, S).unbind(dim=1)
            vh_list = v.reshape(B, H, D, S).unbind(dim=1)
            outs = []
            for qh, kh, vh in zip(qh_list, kh_list, vh_list):
                attn = torch.bmm(qh.transpose(1, 2), kh) + pad_mask
                attn = F.softmax(attn, dim=-1)
                outs.append(torch.bmm(vh, attn.transpose(1, 2)))
            out = torch.stack(outs, dim=1).reshape(B, C, 1, S)
        elif S <= self.block_size:
            # Short sequence: single local mask without block slicing
            attn = torch.bmm(q.transpose(1, 2), k) + pad_mask_bh + full_sw_mask
            attn = F.softmax(attn, dim=-1)
            out = torch.bmm(v, attn.transpose(1, 2)).reshape(B, C, 1, S)
        else:
            # Block-local sliding-window attention: each 128-token query block
            # attends only to its [q_start - half_w, q_end + half_w) KV window.
            outs = []
            bs = self.block_size
            hw = self.half_w
            for bi, q_start in enumerate(range(0, S, bs)):
                q_end = min(S, q_start + bs)
                k_start = max(0, q_start - hw)
                k_end = min(S, q_end + hw)
                qb = q[:, :, q_start:q_end]
                kb = k[:, :, k_start:k_end]
                vb = v[:, :, k_start:k_end]
                mb = pad_mask_bh[:, :, k_start:k_end] + block_sw_masks[bi]
                attn = torch.bmm(qb.transpose(1, 2), kb) + mb
                attn = F.softmax(attn, dim=-1)
                outs.append(torch.bmm(vb, attn.transpose(1, 2)))
            out = torch.cat(outs, dim=2).reshape(B, C, 1, S)

        x = x + self.wo(out)

        m = self.mlp_norm(x)
        u, g = self.wi(m).chunk(2, dim=1)
        x = x + self.mlp_wo(F.gelu(u) * g)
        return x


class ANEModernBertEncoder(nn.Module):
    """ANE-native 4D (B, C, 1, S) ModernBERT encoder -> last_hidden_state [B, S, C].

    Works directly on any Hugging Face ModernBertModel (e.g.
    `sbintuitions/modernbert-ja-130m`, `answerdotai/ModernBERT-base`) without
    requiring a JevLite score head.
    """

    def __init__(self, encoder: nn.Module, seq_len: int, block_size: int = 128):
        super().__init__()
        cfg = encoder.config
        if getattr(cfg, "model_type", None) != "modernbert":
            raise ValueError(
                f"ANEModernBertEncoder requires ModernBERT; got {getattr(cfg, 'model_type', None)!r}"
            )
        self.seq_len = seq_len
        self.block_size = block_size
        self.num_heads = cfg.num_attention_heads
        self.half_w = cfg.local_attention // 2

        self.tok_embeddings = encoder.embeddings.tok_embeddings
        self.emb_norm = LayerNormANE(
            encoder.embeddings.norm.weight,
            encoder.embeddings.norm.bias,
            encoder.embeddings.norm.eps,
        )

        # Precompute static RoPE cos/sin [1, head_dim, S] for both attention types
        pos = torch.arange(seq_len, dtype=torch.long).unsqueeze(0)
        dummy = torch.zeros(1, seq_len, cfg.hidden_size)
        g_cos, g_sin = encoder.rotary_emb(dummy, pos, "full_attention")
        l_cos, l_sin = encoder.rotary_emb(dummy, pos, "sliding_attention")
        self.register_buffer("g_cos", g_cos.transpose(1, 2).contiguous())
        self.register_buffer("g_sin", g_sin.transpose(1, 2).contiguous())
        self.register_buffer("l_cos", l_cos.transpose(1, 2).contiguous())
        self.register_buffer("l_sin", l_sin.transpose(1, 2).contiguous())

        # Static full local mask (used when seq_len <= block_size)
        idx = torch.arange(seq_len)
        full_sw = torch.where(
            (idx.unsqueeze(0) - idx.unsqueeze(1)).abs() <= self.half_w, 0.0, -1e4
        ).unsqueeze(0)
        self.register_buffer("full_sw_mask", full_sw)

        # Static per-block local masks (used when seq_len > block_size)
        self.n_blocks = (seq_len + block_size - 1) // block_size
        for bi, q_start in enumerate(range(0, seq_len, block_size)):
            q_end = min(seq_len, q_start + block_size)
            k_start = max(0, q_start - self.half_w)
            k_end = min(seq_len, q_end + self.half_w)
            qi = torch.arange(q_start, q_end).unsqueeze(1)
            ki = torch.arange(k_start, k_end).unsqueeze(0)
            bm = torch.where((qi - ki).abs() <= self.half_w, 0.0, -1e4).unsqueeze(0)
            self.register_buffer(f"bm_{bi}", bm)

        H = cfg.num_attention_heads
        D = cfg.hidden_size // H
        self.layers = nn.ModuleList(
            [
                BlockLocalANEModernBertLayer(
                    layer,
                    H,
                    D,
                    is_global=(layer.attention_type == "full_attention"),
                    seq_len=seq_len,
                    half_w=self.half_w,
                    block_size=block_size,
                )
                for layer in encoder.layers
            ]
        )
        self.final_norm = LayerNormANE(
            encoder.final_norm.weight,
            encoder.final_norm.bias,
            encoder.final_norm.eps,
        )

    def forward_4d(
        self, input_ids: torch.Tensor, attention_mask: torch.Tensor
    ) -> torch.Tensor:
        B = input_ids.shape[0]
        x = self.tok_embeddings(input_ids).transpose(1, 2).unsqueeze(2)  # [B, C, 1, S]
        x = self.emb_norm(x)

        pad_mask = ((1.0 - attention_mask.to(x.dtype)) * (-1e4)).unsqueeze(1)
        if B == 1:
            pad_mask_bh = pad_mask
        else:
            pad_mask_bh = (
                pad_mask.unsqueeze(1)
                .expand(B, self.num_heads, 1, self.seq_len)
                .reshape(B * self.num_heads, 1, self.seq_len)
            )
        block_masks = [getattr(self, f"bm_{bi}") for bi in range(self.n_blocks)]

        for layer in self.layers:
            if layer.is_global:
                x = layer(
                    x, pad_mask, pad_mask_bh, self.full_sw_mask, block_masks,
                    self.g_cos, self.g_sin,
                )
            else:
                x = layer(
                    x, pad_mask, pad_mask_bh, self.full_sw_mask, block_masks,
                    self.l_cos, self.l_sin,
                )

        return self.final_norm(x)  # [B, C, 1, S]

    def forward(
        self, input_ids: torch.Tensor, attention_mask: torch.Tensor
    ) -> torch.Tensor:
        x = self.forward_4d(input_ids, attention_mask)
        return x.squeeze(2).transpose(1, 2).contiguous()  # [B, S, C]


class ANEJevLite(nn.Module):
    """Drop-in replacement for TokenLogitsWrapper using ANE-native 4D ops."""

    def __init__(self, ref_model: nn.Module, seq_len: int, block_size: int = 128):
        super().__init__()
        if not is_modernbert_encoder(ref_model):
            raise ValueError(
                "ANEJevLite requires a ModernBERT encoder; "
                f"got {getattr(getattr(ref_model.encoder, 'config', None), 'model_type', None)!r}"
            )
        self.seq_len = seq_len
        self.encoder = ANEModernBertEncoder(
            ref_model.encoder, seq_len=seq_len, block_size=block_size
        )
        self.score = linear_to_conv1x1(ref_model.score)

    def forward(
        self, input_ids: torch.Tensor, attention_mask: torch.Tensor
    ) -> torch.Tensor:
        x = self.encoder.forward_4d(input_ids, attention_mask)
        return self.score(x).reshape(input_ids.shape[0], self.seq_len)
