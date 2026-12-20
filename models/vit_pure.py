"""100% Pure Vision Transformer (zero convolutions, zero shifted-patch tricks) for CIFAR-10/100.

Supports:
- Strict Vanilla ViT: --pos abs --pool mean/cls --layerscale 0.0
  (standard non-overlapping linear patchify + absolute pos embedding + Pre-LN MHSA + GELU MLP,
   with proper fan-in patch_proj init, residual depth scaling, DropPath, and FlashAttention/SDPA)
- Modern Pure ViT (still zero convolutions):
  - Axial 2D RoPE (--pos rope2d / abs+rope2d) with centered coordinates
  - Learnable Mixed 2D RoPE (--pos rope2d_mixed / abs+rope2d_mixed, Heo et al. ECCV 2024)
  - 2D Relative Position Bias (--pos rpb2d / abs+rpb2d) with contiguous bias for fast SDPA
  - Mean / CLS / SeqPool (Attention Pooling), LayerScale, QK-Norm, SwiGLU.
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F


def drop_path(x: torch.Tensor, drop_prob: float = 0.0, training: bool = False) -> torch.Tensor:
    if drop_prob == 0.0 or not training:
        return x
    keep_prob = 1.0 - drop_prob
    shape = (x.shape[0],) + (1,) * (x.ndim - 1)
    random_tensor = x.new_empty(shape).bernoulli_(keep_prob)
    return x.div(keep_prob) * random_tensor


class DropPath(nn.Module):
    def __init__(self, drop_prob: float = 0.0):
        super().__init__()
        self.drop_prob = drop_prob

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return drop_path(x, self.drop_prob, self.training)


def build_centered_2d_coords(grid_h: int, grid_w: int):
    """Centered 2D grid coordinates (avoids (0,0) collision with unrotated CLS on even grids)."""
    ys = torch.arange(grid_h, dtype=torch.float32) - (grid_h - 1) / 2.0
    xs = torch.arange(grid_w, dtype=torch.float32) - (grid_w - 1) / 2.0
    gy, gx = torch.meshgrid(ys, xs, indexing="ij")
    return gy.reshape(-1), gx.reshape(-1)


def build_2d_rope_cache(grid_h: int, grid_w: int, head_dim: int, theta: float = 100.0):
    """Build Axial 2D RoPE cos/sin buffers of shape (1, 1, grid_h*grid_w, head_dim)."""
    assert head_dim % 4 == 0, f"head_dim ({head_dim}) must be divisible by 4 for 2D RoPE"
    half = head_dim // 2
    freqs = 1.0 / (theta ** (torch.arange(0, half, 2, dtype=torch.float32) / half))
    gy, gx = build_centered_2d_coords(grid_h, grid_w)

    ang_y = torch.outer(gy, freqs)
    ang_x = torch.outer(gx, freqs)
    ang = torch.cat([ang_y, ang_x], dim=-1)
    cos = torch.stack((torch.cos(ang), torch.cos(ang)), dim=-1).flatten(-2)
    sin = torch.stack((torch.sin(ang), torch.sin(ang)), dim=-1).flatten(-2)
    return cos[None, None, :, :], sin[None, None, :, :]


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    # x: (B, H, N, D), cos/sin: (1, 1 or H, N, D)
    x_even = x[..., 0::2]
    x_odd = x[..., 1::2]
    x_rot = torch.stack((-x_odd, x_even), dim=-1).flatten(-2)
    return x * cos.to(x.dtype) + x_rot * sin.to(x.dtype)


class Attention(nn.Module):
    def __init__(
        self,
        dim: int,
        heads: int = 6,
        qkv_bias: bool = True,
        attn_drop: float = 0.0,
        proj_drop: float = 0.0,
        qk_norm: bool = False,
        use_rpb: bool = False,
        use_rope_mixed: bool = False,
        rope_mixed_theta: float = 10.0,
        grid_size: tuple = (8, 8),
        has_cls: bool = False,
    ):
        super().__init__()
        assert dim % heads == 0
        self.heads = heads
        self.head_dim = dim // heads
        self.attn_drop = attn_drop
        self.has_cls = has_cls

        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.q_norm = nn.LayerNorm(self.head_dim) if qk_norm else nn.Identity()
        self.k_norm = nn.LayerNorm(self.head_dim) if qk_norm else nn.Identity()
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)

        self.use_rope_mixed = use_rope_mixed
        if use_rope_mixed:
            assert self.head_dim % 2 == 0
            gh, gw = grid_size
            gy, gx = build_centered_2d_coords(gh, gw)
            self.register_buffer("grid_y", gy, persistent=False)
            self.register_buffer("grid_x", gx, persistent=False)
            mag = 1.0 / (rope_mixed_theta ** (torch.arange(0, self.head_dim, 2, dtype=torch.float32) / self.head_dim))
            angles = torch.rand(heads, self.head_dim // 2) * (2.0 * math.pi)
            fx = mag[None, :] * torch.cos(angles)
            fy = mag[None, :] * torch.sin(angles)
            self.rope_freqs = nn.Parameter(torch.stack([fy, fx], dim=-1))

        self.use_rpb = use_rpb
        if use_rpb:
            gh, gw = grid_size
            num_rel = (2 * gh - 1) * (2 * gw - 1) + (3 if has_cls else 0)
            self.rel_pos_bias_table = nn.Parameter(torch.zeros(num_rel, heads))
            nn.init.trunc_normal_(self.rel_pos_bias_table, std=0.02)

            coords_h = torch.arange(gh)
            coords_w = torch.arange(gw)
            coords = torch.stack(torch.meshgrid(coords_h, coords_w, indexing="ij"))
            coords_flat = coords.flatten(1)
            rel_coords = coords_flat[:, :, None] - coords_flat[:, None, :]
            rel_coords = rel_coords.permute(1, 2, 0).contiguous()
            rel_coords[:, :, 0] += gh - 1
            rel_coords[:, :, 1] += gw - 1
            rel_coords[:, :, 0] *= 2 * gw - 1
            rel_idx = rel_coords.sum(-1)

            if has_cls:
                n_p = gh * gw
                base = (2 * gh - 1) * (2 * gw - 1)
                full_idx = torch.zeros((n_p + 1, n_p + 1), dtype=torch.long)
                full_idx[1:, 1:] = rel_idx
                full_idx[0, 1:] = base
                full_idx[1:, 0] = base + 1
                full_idx[0, 0] = base + 2
                rel_idx = full_idx
            self.register_buffer("rel_pos_index", rel_idx, persistent=False)

    def forward(self, x: torch.Tensor, rope_cos=None, rope_sin=None) -> torch.Tensor:
        B, N, C = x.shape
        qkv = self.qkv(x).reshape(B, N, 3, self.heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv.unbind(0)
        q = self.q_norm(q)
        k = self.k_norm(k)

        if self.use_rope_mixed:
            fy = self.rope_freqs[:, :, 0]
            fx = self.rope_freqs[:, :, 1]
            ang = self.grid_y[None, :, None] * fy[:, None, :] + self.grid_x[None, :, None] * fx[:, None, :]
            c = torch.cos(ang)
            s = torch.sin(ang)
            rope_cos = torch.stack((c, c), dim=-1).flatten(-2).unsqueeze(0)
            rope_sin = torch.stack((s, s), dim=-1).flatten(-2).unsqueeze(0)

        if rope_cos is not None:
            if self.has_cls:
                q_p = apply_rope(q[:, :, 1:, :], rope_cos, rope_sin)
                k_p = apply_rope(k[:, :, 1:, :], rope_cos, rope_sin)
                q = torch.cat([q[:, :, :1, :], q_p], dim=2)
                k = torch.cat([k[:, :, :1, :], k_p], dim=2)
            else:
                q = apply_rope(q, rope_cos, rope_sin)
                k = apply_rope(k, rope_cos, rope_sin)

        attn_bias = None
        if self.use_rpb:
            bias = self.rel_pos_bias_table[self.rel_pos_index.view(-1)].view(N, N, self.heads)
            attn_bias = bias.permute(2, 0, 1).unsqueeze(0).contiguous().to(q.dtype)

        out = F.scaled_dot_product_attention(
            q,
            k,
            v,
            attn_mask=attn_bias,
            dropout_p=self.attn_drop if self.training else 0.0,
        )
        out = out.transpose(1, 2).reshape(B, N, C)
        return self.proj_drop(self.proj(out))


class MLP(nn.Module):
    def __init__(self, dim: int, hidden_dim: int, drop: float = 0.0, swiglu: bool = False):
        super().__init__()
        self.swiglu = swiglu
        if swiglu:
            h = int(hidden_dim * 2 / 3)
            h = max(8, ((h + 7) // 8) * 8)
            self.fc1 = nn.Linear(dim, h * 2)
            self.fc2 = nn.Linear(h, dim)
        else:
            self.fc1 = nn.Linear(dim, hidden_dim)
            self.fc2 = nn.Linear(hidden_dim, dim)
        self.drop = nn.Dropout(drop)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.swiglu:
            a, b = self.fc1(x).chunk(2, dim=-1)
            x = F.silu(a) * b
            x = self.drop(x)
            return self.drop(self.fc2(x))
        x = F.gelu(self.fc1(x))
        x = self.drop(x)
        return self.drop(self.fc2(x))


class TransformerBlock(nn.Module):
    def __init__(
        self,
        dim: int,
        heads: int,
        mlp_dim: int,
        drop: float = 0.0,
        attn_drop: float = 0.0,
        drop_path_rate: float = 0.0,
        layerscale: float = 0.0,
        qk_norm: bool = False,
        swiglu: bool = False,
        use_rpb: bool = False,
        use_rope_mixed: bool = False,
        rope_mixed_theta: float = 10.0,
        grid_size: tuple = (8, 8),
        has_cls: bool = False,
    ):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = Attention(
            dim=dim,
            heads=heads,
            qkv_bias=True,
            attn_drop=attn_drop,
            proj_drop=drop,
            qk_norm=qk_norm,
            use_rpb=use_rpb,
            use_rope_mixed=use_rope_mixed,
            rope_mixed_theta=rope_mixed_theta,
            grid_size=grid_size,
            has_cls=has_cls,
        )
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = MLP(dim=dim, hidden_dim=mlp_dim, drop=drop, swiglu=swiglu)
        self.drop_path = DropPath(drop_path_rate) if drop_path_rate > 0.0 else nn.Identity()

        if layerscale > 0.0:
            self.gamma1 = nn.Parameter(layerscale * torch.ones(dim))
            self.gamma2 = nn.Parameter(layerscale * torch.ones(dim))
        else:
            self.gamma1 = None
            self.gamma2 = None

    def forward(self, x: torch.Tensor, rope_cos=None, rope_sin=None) -> torch.Tensor:
        a = self.attn(self.norm1(x), rope_cos=rope_cos, rope_sin=rope_sin)
        if self.gamma1 is not None:
            a = self.gamma1 * a
        x = x + self.drop_path(a)

        m = self.mlp(self.norm2(x))
        if self.gamma2 is not None:
            m = self.gamma2 * m
        x = x + self.drop_path(m)
        return x


class PureViT(nn.Module):
    """100% Pure Vision Transformer (non-overlapping linear patch projection + Transformer blocks)."""

    def __init__(
        self,
        image_size: int = 32,
        patch_size: int = 4,
        num_classes: int = 10,
        dim: int = 384,
        depth: int = 8,
        heads: int = 6,
        mlp_ratio: float = 3.0,
        pool: str = "mean",
        pos_type: str = "abs",
        rope_theta: float = 100.0,
        rope_mixed_theta: float = 10.0,
        drop: float = 0.0,
        attn_drop: float = 0.0,
        emb_drop: float = 0.0,
        drop_path_rate: float = 0.05,
        layerscale: float = 0.0,
        qk_norm: bool = False,
        swiglu: bool = False,
        post_patch_norm: bool = False,
    ):
        super().__init__()
        assert image_size % patch_size == 0
        assert pool in ("cls", "mean", "seqpool")
        assert pos_type in ("abs", "rope2d", "abs+rope2d", "rope2d_mixed", "abs+rope2d_mixed", "rpb2d", "abs+rpb2d")

        self.image_size = image_size
        self.patch_size = patch_size
        self.grid_h = image_size // patch_size
        self.grid_w = image_size // patch_size
        self.num_patches = self.grid_h * self.grid_w
        self.pool = pool
        self.pos_type = pos_type
        self.has_cls = pool == "cls"

        patch_dim = 3 * patch_size * patch_size
        self.patch_proj = nn.Linear(patch_dim, dim)
        self.post_patch_norm = nn.LayerNorm(dim) if post_patch_norm else nn.Identity()

        if self.has_cls:
            self.cls_token = nn.Parameter(torch.zeros(1, 1, dim))
            nn.init.trunc_normal_(self.cls_token, std=0.02)
        else:
            self.cls_token = None

        use_abs = pos_type in ("abs", "abs+rope2d", "abs+rope2d_mixed", "abs+rpb2d")
        use_rope_axial = pos_type in ("rope2d", "abs+rope2d")
        use_rope_mixed = pos_type in ("rope2d_mixed", "abs+rope2d_mixed")
        use_rpb = pos_type in ("rpb2d", "abs+rpb2d")

        if use_abs:
            n_tok = self.num_patches + (1 if self.has_cls else 0)
            self.pos_embed = nn.Parameter(torch.zeros(1, n_tok, dim))
            nn.init.trunc_normal_(self.pos_embed, std=0.02)
        else:
            self.pos_embed = None

        if use_rope_axial:
            cos, sin = build_2d_rope_cache(self.grid_h, self.grid_w, dim // heads, theta=rope_theta)
            self.register_buffer("rope_cos", cos, persistent=False)
            self.register_buffer("rope_sin", sin, persistent=False)
        else:
            self.rope_cos = None
            self.rope_sin = None

        self.emb_drop = nn.Dropout(emb_drop)

        mlp_dim = int(dim * mlp_ratio)
        dpr = [x.item() for x in torch.linspace(0, drop_path_rate, depth)]
        self.blocks = nn.ModuleList([
            TransformerBlock(
                dim=dim,
                heads=heads,
                mlp_dim=mlp_dim,
                drop=drop,
                attn_drop=attn_drop,
                drop_path_rate=dpr[i],
                layerscale=layerscale,
                qk_norm=qk_norm,
                swiglu=swiglu,
                use_rpb=use_rpb,
                use_rope_mixed=use_rope_mixed,
                rope_mixed_theta=rope_mixed_theta,
                grid_size=(self.grid_h, self.grid_w),
                has_cls=self.has_cls,
            )
            for i in range(depth)
        ])

        self.norm = nn.LayerNorm(dim)
        self.attn_pool = nn.Linear(dim, 1) if pool == "seqpool" else None
        self.head = nn.Linear(dim, num_classes)

        self.apply(self._init_weights)

        # Fan-in scaling for patch projection (critical for small patch sizes like patch=2)
        nn.init.trunc_normal_(self.patch_proj.weight, std=patch_dim ** -0.5)
        if self.patch_proj.bias is not None:
            nn.init.zeros_(self.patch_proj.bias)

        # Depth-scaled residual output projections when LayerScale is disabled
        if layerscale == 0.0:
            res_scale = 1.0 / math.sqrt(2.0 * depth)
            for blk in self.blocks:
                blk.attn.proj.weight.data.mul_(res_scale)
                blk.mlp.fc2.weight.data.mul_(res_scale)

    @staticmethod
    def _init_weights(m):
        if isinstance(m, nn.Linear):
            nn.init.trunc_normal_(m.weight, std=0.02)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.LayerNorm):
            nn.init.ones_(m.weight)
            nn.init.zeros_(m.bias)

    def forward(self, img: torch.Tensor) -> torch.Tensor:
        B, C, H, W = img.shape
        p = self.patch_size
        x = img.reshape(B, C, self.grid_h, p, self.grid_w, p)
        x = x.permute(0, 2, 4, 3, 5, 1).reshape(B, self.num_patches, p * p * C)
        x = self.post_patch_norm(self.patch_proj(x))

        if self.cls_token is not None:
            cls = self.cls_token.expand(B, -1, -1)
            x = torch.cat([cls, x], dim=1)

        if self.pos_embed is not None:
            x = x + self.pos_embed

        x = self.emb_drop(x)

        for blk in self.blocks:
            x = blk(x, rope_cos=self.rope_cos, rope_sin=self.rope_sin)

        x = self.norm(x)
        if self.pool == "cls":
            feat = x[:, 0]
        elif self.pool == "mean":
            feat = x.mean(dim=1)
        elif self.pool == "seqpool":
            w = F.softmax(self.attn_pool(x), dim=1)
            feat = (x * w).sum(dim=1)
        else:
            raise ValueError(self.pool)
        return self.head(feat)
