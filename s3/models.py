# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.

# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


def sincos_table(dim, grid, scale=1.0):
    """Fixed sine-cosine position embeddings of a square token grid; `scale` is the
    spacing of neighbouring tokens."""

    def table(d, pos):
        omega = 1.0 / 10000 ** (torch.arange(d // 2, dtype=torch.float64) / (d / 2.0))
        out = pos.reshape(-1).double()[:, None] * omega[None]
        return torch.cat([out.sin(), out.cos()], dim=1)

    g = torch.arange(grid, dtype=torch.float32) * float(scale)
    w, h = torch.meshgrid(g, g, indexing="xy")
    return torch.cat([table(dim // 2, h), table(dim // 2, w)], dim=1).float()


def rope_table(dim, grid, scale=1.0, theta=10000.0):
    """Rotary position angles of the same grid, stored as cosines and sines."""
    half = dim // 2
    freqs = (
        1.0 / theta ** (torch.arange(0, half, 2).float() / half)
    ).repeat_interleave(2)
    t = (torch.arange(grid).float()[:, None] * float(scale)) * freqs[None]
    rows, cols = t[:, None].expand(grid, grid, half), t[None].expand(grid, grid, half)
    f = torch.cat([rows, cols], dim=-1).reshape(grid * grid, dim)
    return torch.cat([f.cos(), f.sin()], dim=-1)


def modulate(x, shift, scale):
    """Features scaled and shifted by their conditioning."""
    return x * (1 + scale) + shift


def rotate_half(x):
    x1, x2 = x.unflatten(-1, (-1, 2)).unbind(dim=-1)
    return torch.stack((-x2, x1), dim=-1).flatten(-2)


def apply_rope(x, rope):
    """Attention queries or keys rotated by the angles of their grid positions."""
    cos, sin = rope.unsqueeze(1).chunk(2, dim=-1)
    return x * cos + rotate_half(x) * sin


class Standardize(nn.Module):
    """A vector standardised with a stored mean and standard deviation: here, those of
    the pooled caption vectors."""

    def __init__(self, dim):
        super().__init__()
        self.register_buffer("mean", torch.zeros(dim))
        self.register_buffer("std", torch.ones(dim))

    def forward(self, x):
        return (x - self.mean) / self.std


class SwiGLU(nn.Module):
    """The feed-forward layer of a generator block."""

    def __init__(self, dim, hidden):
        super().__init__()
        self.w12 = nn.Linear(dim, 2 * hidden)
        self.w3 = nn.Linear(hidden, dim)

    def forward(self, x):
        x1, x2 = self.w12(x).chunk(2, dim=-1)
        return self.w3(F.silu(x1) * x2)


class TextProjector(nn.Module):
    """The caption at the generator's width: tokens to attend to and a pooled vector to
    modulate with. Holds the learned null caption that stands in for rows without
    one."""

    def __init__(self, text_dim, hidden):
        super().__init__()
        self.kv_proj = nn.Sequential(
            nn.Linear(text_dim, hidden), nn.SiLU(), nn.Linear(hidden, hidden)
        )
        self.pooled_proj = nn.Sequential(
            nn.Linear(text_dim, hidden), nn.SiLU(), nn.Linear(hidden, hidden)
        )
        self.null_kv = nn.Parameter(torch.zeros(1, 1, hidden))
        self.null_cond = nn.Parameter(torch.zeros(1, 1, hidden))

    def forward(self, seq, pooled, null=None):
        kv = self.kv_proj(seq)
        cond = self.pooled_proj(pooled).unsqueeze(1)
        if null is not None:
            m = null.view(-1, 1, 1)
            kv = torch.where(m, self.null_kv.expand_as(kv), kv)
            cond = torch.where(m, self.null_cond.expand_as(cond), cond)
        return kv, cond


class MMDiTBlock(nn.Module):
    """One generator block. Caption tokens and image tokens keep separate weights and
    meet in one joint attention; the pooled caption vector modulates both."""

    def __init__(self, hidden, heads, mlp_hidden, eps=1e-6):
        super().__init__()
        self.heads, self.head_dim = heads, hidden // heads
        self.norm1_image = nn.RMSNorm(hidden, eps=eps, elementwise_affine=False)
        self.norm2_image = nn.RMSNorm(hidden, eps=eps, elementwise_affine=False)
        self.norm1_text = nn.RMSNorm(hidden, eps=eps, elementwise_affine=False)
        self.norm2_text = nn.RMSNorm(hidden, eps=eps, elementwise_affine=False)
        self.qkv_image = nn.Linear(hidden, 3 * hidden)
        self.qkv_text = nn.Linear(hidden, 3 * hidden)
        self.proj_image = nn.Linear(hidden, hidden)
        self.proj_text = nn.Linear(hidden, hidden)
        self.mlp_image = SwiGLU(hidden, mlp_hidden)
        self.mlp_text = SwiGLU(hidden, mlp_hidden)
        self.adaLN_modulation_image = nn.Sequential(
            nn.SiLU(), nn.Linear(hidden, 6 * hidden)
        )
        self.adaLN_modulation_text = nn.Sequential(
            nn.SiLU(), nn.Linear(hidden, 6 * hidden)
        )

    def _qkv(self, x, B, N):
        return (
            x.view(B, N, 3, self.heads, self.head_dim).permute(2, 0, 3, 1, 4).unbind(0)
        )

    def forward(self, x, c, cond, rope, attn_mask):
        B, N, D = x.shape
        T = c.shape[1]
        sh_a_i, sc_a_i, g_a_i, sh_m_i, sc_m_i, g_m_i = self.adaLN_modulation_image(
            cond
        ).chunk(6, dim=-1)
        sh_a_t, sc_a_t, g_a_t, sh_m_t, sc_m_t, g_m_t = self.adaLN_modulation_text(
            cond
        ).chunk(6, dim=-1)
        q_i, k_i, v_i = self._qkv(
            self.qkv_image(modulate(self.norm1_image(x), sh_a_i, sc_a_i)), B, N
        )
        q_t, k_t, v_t = self._qkv(
            self.qkv_text(modulate(self.norm1_text(c), sh_a_t, sc_a_t)), B, T
        )
        q_i, k_i = apply_rope(q_i, rope), apply_rope(k_i, rope)
        q, k, v = (torch.cat(p, dim=2) for p in ((q_t, q_i), (k_t, k_i), (v_t, v_i)))
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask)
        out = out.transpose(1, 2).reshape(B, T + N, D)
        x = x + g_a_i * self.proj_image(out[:, T:])
        c = c + g_a_t * self.proj_text(out[:, :T])
        x = x + g_m_i * self.mlp_image(modulate(self.norm2_image(x), sh_m_i, sc_m_i))
        c = c + g_m_t * self.mlp_text(modulate(self.norm2_text(c), sh_m_t, sc_m_t))
        return x, c


class FinalLayer(nn.Module):
    """The generator's output layer: image tokens back to the width of the latent."""

    def __init__(self, hidden, out_dim, eps=1e-6):
        super().__init__()
        self.norm = nn.LayerNorm(hidden, elementwise_affine=False, eps=eps)
        self.linear = nn.Linear(hidden, out_dim)
        self.adaLN_modulation = nn.Sequential(nn.SiLU(), nn.Linear(hidden, 2 * hidden))

    def forward(self, x, c):
        shift, scale = self.adaLN_modulation(c).chunk(2, dim=1)
        return self.linear(
            modulate(self.norm(x), shift.unsqueeze(1), scale.unsqueeze(1))
        )


class Generator(nn.Module):
    """G: a point of the sphere [B, N, C] and a caption -> a prediction of the clean
    latent. No timestep input."""

    def __init__(
        self,
        latent_dim=768,
        grid_size=32,
        base_grid_size=16,
        hidden_size=1024,
        depth=24,
        num_heads=16,
        mlp_hidden=2730,
        text_dim=2048,
        max_text_tokens=256,
    ):
        super().__init__()
        self.base_grid, self.base_tokens = base_grid_size, base_grid_size**2
        self.hidden, self.head_dim = hidden_size, hidden_size // num_heads
        self.x_embedder = nn.Linear(latent_dim, hidden_size)
        self.register_buffer(
            "pos_embed",
            sincos_table(hidden_size, grid_size, base_grid_size / grid_size)[None],
        )
        self.register_buffer(
            "rope",
            rope_table(self.head_dim, grid_size, base_grid_size / grid_size)[None],
        )
        self.text_projector = TextProjector(text_dim, hidden_size)
        self.pooled_stats = Standardize(text_dim)
        self.text_pos_embed = nn.Parameter(torch.zeros(1, max_text_tokens, hidden_size))
        self.blocks = nn.ModuleList(
            MMDiTBlock(hidden_size, num_heads, mlp_hidden) for _ in range(depth)
        )
        self.final_layer = FinalLayer(hidden_size, latent_dim)

    def positions(self, num_tokens):
        """Position tables of the token grid, built on the fly for a grid other than the
        default one."""
        if num_tokens == self.pos_embed.shape[1]:
            return self.pos_embed, self.rope
        g = math.isqrt(num_tokens)
        device = self.pos_embed.device
        return (
            sincos_table(self.hidden, g, self.base_grid / g)[None].to(device),
            rope_table(self.head_dim, g, self.base_grid / g)[None].to(device),
        )

    def caption(self, seq, pooled, mask, null):
        """Caption tokens, the pooled conditioning and the text mask; the `null` rows
        read the learned null caption."""
        kv, cond = self.text_projector(seq, self.pooled_stats(pooled), null)
        if null is not None:
            mask = mask.clone()
            mask[null] = 0
            mask[null, 0] = 1
        return kv + self.text_pos_embed[:, : seq.shape[1]], cond, mask

    def attention_mask(self, text_mask, keep, x):
        """Attention bias over caption and image keys. Padding is masked out, and
        caption keys get log(N / N_base), so the caption keeps its share of attention on
        grids finer than the base grid."""
        keep = torch.cat([text_mask.bool(), keep], dim=1)
        B, K = keep.shape
        mask = torch.zeros(B, 1, 1, K, dtype=x.dtype, device=x.device)
        mask[..., : text_mask.shape[1]] = math.log(x.shape[1] / self.base_tokens)
        return mask.masked_fill(~keep.view(B, 1, 1, K), float("-inf"))

    def transformer(self, h, c, cond, rope, attn_mask):
        for block in self.blocks:
            h, c = block(h, c, cond, rope, attn_mask)
        return h

    def forward(self, x, seq, pooled, mask, null=None):
        B, N, _ = x.shape
        c, cond, mask = self.caption(seq, pooled, mask, null)
        attn_mask = self.attention_mask(
            mask, torch.ones(B, N, dtype=torch.bool, device=x.device), x
        )
        pos, rope = self.positions(N)
        h = self.transformer(
            self.x_embedder(x) + pos, c, cond, rope.expand(B, -1, -1), attn_mask
        )
        return self.final_layer(h, cond.squeeze(1))


class SelfAttention(nn.Module):
    """Self-attention over the decoder's tokens."""

    def __init__(self, hidden, heads):
        super().__init__()
        self.heads, self.head_dim = heads, hidden // heads
        self.query = nn.Linear(hidden, hidden)
        self.key = nn.Linear(hidden, hidden)
        self.value = nn.Linear(hidden, hidden)
        self.dense = nn.Linear(hidden, hidden)

    def forward(self, x):
        b, n, c = x.shape
        q, k, v = (
            f(x).view(b, n, self.heads, self.head_dim).transpose(1, 2)
            for f in (self.query, self.key, self.value)
        )
        return self.dense(
            F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(b, n, c)
        )


class CrossAttention(nn.Module):
    """Attention from the decoder's tokens to the caption tokens."""

    def __init__(self, hidden, heads):
        super().__init__()
        self.heads, self.head_dim = heads, hidden // heads
        self.q_proj = nn.Linear(hidden, hidden, bias=False)
        self.kv_proj = nn.Linear(hidden, 2 * hidden, bias=False)
        self.proj = nn.Linear(hidden, hidden)

    def forward(self, x, text, mask):
        b, n, c = x.shape
        q = self.q_proj(x).view(b, n, self.heads, self.head_dim).transpose(1, 2)
        k, v = (
            t.view(b, -1, self.heads, self.head_dim).transpose(1, 2)
            for t in self.kv_proj(text).chunk(2, dim=-1)
        )
        out = F.scaled_dot_product_attention(
            q, k, v, attn_mask=mask.bool().view(b, 1, 1, -1)
        )
        return self.proj(out.transpose(1, 2).reshape(b, n, c))


class DecoderTextProjector(nn.Module):
    """The caption at the decoder's width: tokens for cross-attention and a pooled
    vector to modulate with."""

    def __init__(self, text_dim, hidden, kv_hidden_ratio):
        super().__init__()
        kv_hidden = int(hidden * kv_hidden_ratio)
        self.kv_proj = nn.Sequential(
            nn.Linear(text_dim, kv_hidden),
            nn.SiLU(),
            nn.Linear(kv_hidden, hidden),
            nn.LayerNorm(hidden),
        )
        self.pooled_proj = nn.Sequential(
            nn.Linear(text_dim, hidden), nn.SiLU(), nn.Linear(hidden, hidden)
        )


class DecoderBlock(nn.Module):
    """One decoder block: self-attention and a feed-forward layer."""

    def __init__(self, hidden, heads, mlp_hidden, eps=1e-12, text_conditioning=True):
        super().__init__()
        self.text_conditioning = text_conditioning
        self.layernorm_before = nn.LayerNorm(hidden, eps=eps)
        self.attention = SelfAttention(hidden, heads)
        if text_conditioning:
            self.norm_xa = nn.LayerNorm(hidden, eps=eps)
            self.cross_attn = CrossAttention(hidden, heads)
            self.gate_xa = nn.Parameter(torch.zeros(1))
        self.layernorm_after = nn.LayerNorm(hidden, eps=eps)
        self.intermediate = nn.Linear(hidden, mlp_hidden)
        self.output = nn.Linear(mlp_hidden, hidden)
        self.scale_shift_table = nn.Parameter(torch.zeros(6, hidden))

    def forward(self, x, text, mask, mod):
        sh_a, sc_a, g_a, sh_m, sc_m, g_m = (
            (self.scale_shift_table[None] + mod).unsqueeze(2).unbind(1)
        )
        h = x + (1 + g_a) * self.attention(self.layernorm_before(x) * (1 + sc_a) + sh_a)
        if self.text_conditioning:
            h = h + self.gate_xa * self.cross_attn(self.norm_xa(h), text, mask)
        return h + (1 + g_m) * self.output(
            F.gelu(self.intermediate(self.layernorm_after(h) * (1 + sc_m) + sh_m))
        )


class Decoder(nn.Module):
    """D: a latent on the sphere [B, N, C] and a caption -> an image [B, 3, 16 g, 16 g]
    in [-1, 1], g = sqrt(N). The architecture follows the ViT decoder of RAE."""

    def __init__(
        self,
        latent_dim=768,
        grid_size=32,
        patch_size=16,
        hidden_size=1152,
        depth=28,
        num_heads=16,
        mlp_hidden=4096,
        text_dim=2048,
        kv_hidden_ratio=2.0,
        eps=1e-12,
        base_grid_size=16,
        text_conditioning=True,
    ):
        super().__init__()
        self.patch, self.hidden, self.base_grid = (
            patch_size,
            hidden_size,
            base_grid_size,
        )
        self.text_conditioning = text_conditioning
        self.decoder_embed = nn.Linear(latent_dim, hidden_size)
        self.trainable_cls_token = nn.Parameter(torch.zeros(1, 1, hidden_size))
        self.register_buffer("decoder_pos_embed", self.position_table(grid_size))
        self.blocks = nn.ModuleList(
            DecoderBlock(hidden_size, num_heads, mlp_hidden, eps, text_conditioning)
            for _ in range(depth)
        )
        self.decoder_norm = nn.LayerNorm(hidden_size, eps=eps)
        self.decoder_pred = nn.Linear(hidden_size, patch_size * patch_size * 3)
        if text_conditioning:
            self.text_projector = DecoderTextProjector(
                text_dim, hidden_size, kv_hidden_ratio
            )
            self.pooled_stats = Standardize(text_dim)
            self.t_block = nn.Sequential(
                nn.SiLU(), nn.Linear(hidden_size, 8 * hidden_size)
            )
        self.final_scale_shift_table = nn.Parameter(torch.zeros(2, hidden_size))

    def position_table(self, grid):
        return torch.cat(
            [
                torch.zeros(1, self.hidden),
                sincos_table(self.hidden, grid, self.base_grid / grid),
            ]
        )[None]

    def forward(self, z, seq=None, pooled=None, mask=None):
        b, g, p = z.shape[0], math.isqrt(z.shape[1]), self.patch
        text, mod = None, z.new_zeros(1, 8, self.hidden)
        if self.text_conditioning:
            text = self.text_projector.kv_proj(seq)
            cond = self.text_projector.pooled_proj(self.pooled_stats(pooled))
            mod = self.t_block(cond).view(b, 8, self.hidden)
        pos = self.decoder_pos_embed
        if pos.shape[1] != z.shape[1] + 1:
            pos = self.position_table(g).to(pos.device)
        x = (
            torch.cat(
                [self.trainable_cls_token.expand(b, -1, -1), self.decoder_embed(z)],
                dim=1,
            )
            + pos
        )
        for block in self.blocks:
            x = block(x, text, mask, mod[:, :6])
        sh, sc = (
            (self.final_scale_shift_table[None] + mod[:, 6:]).unsqueeze(2).unbind(1)
        )
        x = self.decoder_pred(self.decoder_norm(x) * (1 + sc) + sh)[:, 1:]
        return (
            x.view(b, g, g, p, p, 3)
            .permute(0, 5, 1, 3, 2, 4)
            .reshape(b, 3, g * p, g * p)
        )


class DepthHead(nn.Module):
    """Latent tokens [B, N, C] -> relative inverse depth [B, up g, up g], larger for
    nearer points."""

    def __init__(self, latent_dim=768, hidden_size=256, up=4):
        super().__init__()
        self.net = nn.Sequential(
            nn.BatchNorm2d(latent_dim),
            nn.Conv2d(latent_dim, hidden_size, 3, padding=1),
            nn.GroupNorm(32, hidden_size),
            nn.GELU(),
            nn.Conv2d(hidden_size, hidden_size, 3, padding=1),
            nn.GroupNorm(32, hidden_size),
            nn.GELU(),
            nn.Conv2d(hidden_size, up * up, 1),
            nn.PixelShuffle(up),
        )

    def forward(self, tokens):
        b, n, d = tokens.shape
        g = math.isqrt(n)
        return self.net(tokens.transpose(1, 2).reshape(b, d, g, g))[:, 0]


class SegHead(nn.Module):
    """Latent tokens [B, N, C] -> probabilities of the 133 COCO-panoptic classes [B,
    133, 4 g, 4 g]."""

    def __init__(self, latent_dim=768, hidden_size=256, num_classes=133, up=4):
        super().__init__()
        self.net = nn.Sequential(
            nn.BatchNorm2d(latent_dim),
            nn.Conv2d(latent_dim, hidden_size, 3, padding=1),
            nn.GroupNorm(32, hidden_size),
            nn.GELU(),
            nn.Conv2d(hidden_size, hidden_size, 3, padding=1),
            nn.GroupNorm(32, hidden_size),
            nn.GELU(),
            nn.Conv2d(hidden_size, num_classes * up * up, 1),
            nn.PixelShuffle(up),
        )

    def forward(self, tokens):
        b, n, d = tokens.shape
        g = math.isqrt(n)
        return self.net(tokens.transpose(1, 2).reshape(b, d, g, g)).softmax(1)
