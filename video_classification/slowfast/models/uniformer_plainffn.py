"""Plain Stage 3 FFN controls for UniFormer Asym-D + CGTD-C."""

from .build import MODEL_REGISTRY
from .uniformer import Mlp
from .uniformer_asym_stage3 import UniformerAsymD


class _UniformerDPlain(UniformerAsymD):
    def __init__(self, cfg):
        super().__init__(cfg)
        # Keep the global MLP_RATIO intact for the other three stages.
        for block in self.blocks3:
            block.mlp = Mlp(
                in_features=block.mlp.fc1.in_features,
                hidden_features=self.stage3_hidden,
                drop=block.mlp.drop.p,
            )
            block.mlp.apply(self._init_weights)


@MODEL_REGISTRY.register()
class UniformerDPlain560(_UniformerDPlain):
    """Match CGTD-C projection MACs at T=2: 2 * 560 = 960 + 160."""

    stage3_hidden = 560


@MODEL_REGISTRY.register()
class UniformerDPlain960(_UniformerDPlain):
    """Match CGTD-C parameters: its difference branch shares the common weights."""

    stage3_hidden = 960
