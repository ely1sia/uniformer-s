"""UniFormer-S global attention variants A and D with full-width V."""

import torch
import torch.nn as nn

from .build import MODEL_REGISTRY
from .uniformer import Uniformer


class AsymmetricAttention(nn.Module):
    def __init__(self, original, qk_head_dim=32):
        super().__init__()
        dim = original.qkv.in_features
        self.num_heads = original.num_heads
        self.qk_head_dim = qk_head_dim
        self.v_head_dim = dim // self.num_heads
        self.scale = qk_head_dim ** -0.5
        qk_dim = self.num_heads * qk_head_dim
        self.widths = (qk_dim, qk_dim, dim)
        self.qkv = nn.Linear(dim, sum(self.widths), bias=original.qkv.bias is not None)
        self.attn_drop = original.attn_drop
        self.proj = original.proj
        self.proj_drop = original.proj_drop

    def forward(self, x):
        b, n, c = x.shape
        # One projection per block, followed by views of Q, K and V.
        q, k, v = torch.split(self.qkv(x), self.widths, dim=-1)
        q = q.reshape(b, n, self.num_heads, self.qk_head_dim).transpose(1, 2)
        k = k.reshape(b, n, self.num_heads, self.qk_head_dim).transpose(1, 2)
        v = v.reshape(b, n, self.num_heads, self.v_head_dim).transpose(1, 2)

        scores = (q @ k.transpose(-2, -1)) * self.scale
        attn = self.attn_drop(scores.softmax(dim=-1))
        out = (attn @ v).transpose(1, 2).reshape(b, n, c)
        return self.proj_drop(self.proj(out))


class _AsymmetricUniformer(Uniformer):
    """Reuse baseline blocks and replace only the specified attention layers."""

    def __init__(self, cfg):
        if cfg.UNIFORMER.SPLIT or cfg.UNIFORMER.PRETRAIN_NAME:
            raise ValueError("Asymmetric variants require joint attention and scratch training")
        super().__init__(cfg)
        for stage, width in self.qk_head_dims:
            for block in getattr(self, stage):
                block.attn = AsymmetricAttention(block.attn, qk_head_dim=width)
                self._init_weights(block.attn.qkv)


@MODEL_REGISTRY.register()
class UniformerAsymStage3(_AsymmetricUniformer):
    """A: Stage 3 Q/K = 32, Stage 4 unchanged."""

    qk_head_dims = (("blocks3", 32),)


@MODEL_REGISTRY.register()
class UniformerAsymD(_AsymmetricUniformer):
    """D: Stage 3 Q/K = 16, Stage 4 Q/K = 32 per head."""

    qk_head_dims = (("blocks3", 16), ("blocks4", 32))
