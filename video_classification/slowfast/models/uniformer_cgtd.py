"""Context-guided temporal difference FFNs for the two time steps of UniFormer-S."""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from .build import MODEL_REGISTRY
from .uniformer import Mlp
from .uniformer_asym_stage3 import UniformerAsymD


class CGTDFFN(nn.Module):
    """Use a shared, bias-free subset of the common FFN for the signed difference."""

    def __init__(self, mlp, diff_dim):
        super().__init__()
        if not 0 < diff_dim <= mlp.fc1.out_features:
            raise ValueError("diff_dim must be within the common hidden width")
        self.fc1, self.fc2 = mlp.fc1, mlp.fc2
        self.act, self.drop = mlp.act, mlp.drop
        self.diff_dim = diff_dim

    @staticmethod
    def gelu_derivative(z):
        cdf = 0.5 * (1.0 + torch.erf(z / math.sqrt(2.0)))
        pdf = torch.exp(-0.5 * z.square()) / math.sqrt(2.0 * math.pi)
        return cdf + z * pdf

    def forward(self, x):
        # SABlock flattens (T,H,W) in that order. Each half is one spatial grid.
        first, second = x.chunk(2, dim=1)
        common = (first + second) * 0.5
        diff = (second - first) * 0.5

        z = self.fc1(common)
        center = self.fc2(self.drop(self.act(z)))

        # Reuse the same k hidden channels in the gate and both projections.
        k = self.diff_dim
        delta = F.linear(diff, self.fc1.weight[:k])
        gate = self.gelu_derivative(z[..., :k])
        delta = F.linear(gate * delta, self.fc2.weight[:, :k])
        return self.drop(torch.cat((center - delta, center + delta), dim=1))


class _UniformerDCGTD(UniformerAsymD):
    """Keep D attention, all residual paths, and all non-Stage-3 FFNs intact."""

    def __init__(self, cfg):
        super().__init__(cfg)
        for block in self.blocks3:
            mlp = block.mlp
            if mlp.fc1.out_features != self.common_dim:
                mlp = Mlp(mlp.fc1.in_features, self.common_dim, drop=mlp.drop.p)
                mlp.apply(self._init_weights)
            block.mlp = CGTDFFN(mlp, self.diff_dim)

    def forward_features(self, x):
        # The temporal stem uses kernel 3, stride 2, padding 1. Later strides are 1.
        if (x.size(2) + 1) // 2 != 2:
            raise ValueError("CGTD requires two Stage 3 time steps (3 or 4 input frames)")
        return super().forward_features(x)


@MODEL_REGISTRY.register()
class UniformerDCGTDA(_UniformerDCGTD):
    common_dim = 1280
    diff_dim = 320


@MODEL_REGISTRY.register()
class UniformerDCGTDC(_UniformerDCGTD):
    common_dim = 960
    diff_dim = 160
