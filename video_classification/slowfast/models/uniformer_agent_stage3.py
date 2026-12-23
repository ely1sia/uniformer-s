"""UniFormer-S with global 3D Agent Attention in Stage 3 only."""

import torch
import torch.nn as nn
import torch.nn.functional as F
from timm.models.layers import trunc_normal_

from .build import MODEL_REGISTRY
from .uniformer import Uniformer


class AgentPositionBias(nn.Module):
    """One direction of the agent-to-grid bias, shared across the batch."""

    def __init__(self, heads, agents, grid):
        super().__init__()
        t, h, w = grid
        self.volume = nn.Parameter(torch.empty(heads, agents, t, h, w))
        self.time = nn.Parameter(torch.empty(heads, agents, t, 1, 1))
        self.height = nn.Parameter(torch.empty(heads, agents, 1, h, 1))
        self.width = nn.Parameter(torch.empty(heads, agents, 1, 1, w))
        for param in self.parameters():
            trunc_normal_(param, std=0.02)

    def forward(self, grid):
        bias = self.volume + self.time + self.height + self.width
        if bias.shape[-3:] != grid:
            bias = F.interpolate(bias, size=grid, mode="trilinear", align_corners=False)
        return bias.flatten(2)  # heads, agents, T*H*W


class GlobalAgentAttention3D(nn.Module):
    """Pool Q once per clip and use every spatiotemporal token in both passes."""

    def __init__(self, attention, grid):
        super().__init__()
        # Reuse the original, already initialized UniFormer projections.
        self.qkv = attention.qkv
        self.proj = attention.proj
        self.attn_drop = attention.attn_drop
        self.proj_drop = attention.proj_drop
        self.num_heads = attention.num_heads
        self.scale = attention.scale
        dim = self.qkv.in_features
        agent_grid = (2, 4, 4)
        count = agent_grid[0] * agent_grid[1] * agent_grid[2]
        self.pool = nn.AdaptiveAvgPool3d(agent_grid)
        self.to_agents = AgentPositionBias(self.num_heads, count, grid)
        self.to_tokens = AgentPositionBias(self.num_heads, count, grid)
        self.dwc = nn.Conv3d(dim, dim, kernel_size=3, padding=1, groups=dim)

    def _heads(self, x):
        b, n, c = x.shape
        return x.reshape(b, n, self.num_heads, c // self.num_heads).transpose(1, 2)

    def forward(self, x, grid):
        b, n, c = x.shape
        q, k, v = self.qkv(x).chunk(3, dim=-1)
        q_map = q.transpose(1, 2).reshape(b, c, *grid)
        agents = self._heads(self.pool(q_map).flatten(2).transpose(1, 2))

        # Each agent aggregates values from the entire clip.
        scores = (agents * self.scale) @ self._heads(k).transpose(-2, -1)
        weights = (scores + self.to_agents(grid)).softmax(dim=-1)
        summary = self.attn_drop(weights) @ self._heads(v)

        # Every query reads all agents, with a separate directional bias.
        scores = (self._heads(q) * self.scale) @ agents.transpose(-2, -1)
        weights = (scores + self.to_tokens(grid).transpose(-2, -1)).softmax(dim=-1)
        out = (self.attn_drop(weights) @ summary).transpose(1, 2).reshape(b, n, c)
        local = self.dwc(v.transpose(1, 2).reshape(b, c, *grid))
        out = out + local.flatten(2).transpose(1, 2)
        return self.proj_drop(self.proj(out))


class AgentSABlock(nn.Module):
    """Keep SABlock's residual paths and pass the actual feature grid to attention."""

    def __init__(self, block, grid):
        super().__init__()
        self.pos_embed = block.pos_embed
        self.norm1 = block.norm1
        self.attn = GlobalAgentAttention3D(block.attn, grid)
        self.drop_path = block.drop_path
        self.norm2 = block.norm2
        self.mlp = block.mlp

    def forward(self, x):
        x = x + self.pos_embed(x)
        shape = x.shape
        x = x.flatten(2).transpose(1, 2)
        x = x + self.drop_path(self.attn(self.norm1(x), shape[2:]))
        x = x + self.drop_path(self.mlp(self.norm2(x)))
        return x.transpose(1, 2).reshape(shape)


@MODEL_REGISTRY.register()
class UniformerAgentStage3(Uniformer):
    def __init__(self, cfg):
        if cfg.UNIFORMER.SPLIT:
            raise ValueError("UniformerAgentStage3 requires UNIFORMER.SPLIT=False")
        super().__init__(cfg)
        # Stem: temporal stride 2. Spatial strides through Stage 3: 4, 2, 2.
        side = cfg.DATA.TRAIN_CROP_SIZE // 16
        grid = ((cfg.DATA.NUM_FRAMES + 1) // 2, side, side)
        self.blocks3 = nn.ModuleList(AgentSABlock(block, grid) for block in self.blocks3)
