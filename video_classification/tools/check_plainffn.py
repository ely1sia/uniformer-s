"""Single-GPU, synthetic smoke check for the two plain FFN controls."""

import sys
from pathlib import Path

import torch
import torch.nn.functional as F

from slowfast.config.defaults import assert_and_infer_cfg, get_cfg
from slowfast.models import build_model
from slowfast.models.optimizer import construct_optimizer
from slowfast.models.uniformer import Mlp


def load(path):
    cfg = get_cfg()
    cfg.merge_from_file(str(path))
    cfg = assert_and_infer_cfg(cfg)
    torch.manual_seed(cfg.RNG_SEED)
    return cfg, build_model(cfg).eval()


def main(config, width):
    exp = config.parent.parent
    _, base = load(exp / "uniformer_s_asym_d_3x32_ucf101_scratch/config.yaml")
    cfg, model = load(config)
    assert cfg.MODEL.MODEL_NAME == f"UniformerDPlain{width}"
    assert len(model.blocks3) == 8
    for block in model.blocks3:
        assert type(block.mlp) is Mlp
        assert block.mlp.fc1.weight.shape == (width, 320)
        assert block.mlp.fc2.weight.shape == (320, width)
        assert block.attn.qk_head_dim == 16
    assert all(b.attn.qk_head_dim == 32 for b in model.blocks4)
    ref = base.state_dict()
    state = model.state_dict()
    assert ref.keys() == state.keys()
    for name in ref:
        if not (name.startswith("blocks3.") and ".mlp." in name):
            assert torch.equal(ref[name], state[name]), name
    del ref, state, base
    params = sum(p.numel() for p in model.parameters())
    print(f"PASS D backbone, Stage 3 width {width}, {params:,} parameters")

    _, cgtd = load(exp / "uniformer_s_asym_d_cgtd_c_3x32_ucf101_scratch/config.yaml")
    if width == 960:
        assert params == sum(p.numel() for p in cgtd.parameters())
        print("PASS equal parameter count to CGTD-C")
    else:
        for block in cgtd.blocks3:
            assert 2 * width == block.mlp.fc1.out_features + block.mlp.diff_dim
        print("PASS equal Stage 3 FFN projection MACs at T=2")
    del cgtd

    inputs = [torch.randn(2, 3, 3, 224, 224, device="cuda")]
    with torch.no_grad():
        logits = model(inputs)
        assert logits.shape == (2, 101) and torch.isfinite(logits).all()
    model.train()
    opt = construct_optimizer(model, cfg)
    opt.zero_grad()
    loss = F.cross_entropy(model(inputs), torch.tensor([0, 1], device="cuda"))
    assert torch.isfinite(loss)
    loss.backward()
    for block in model.blocks3:
        for layer in (block.mlp.fc1, block.mlp.fc2):
            grad = layer.weight.grad
            assert grad is not None and torch.isfinite(grad).all() and grad.abs().sum() > 0
    weight = model.blocks3[0].mlp.fc1.weight
    before = weight.detach().clone()
    opt.step()
    assert torch.isfinite(weight).all() and not torch.equal(before, weight)
    print(f"PASS forward, backward and AdamW update, loss={loss.item():.4f}")


if __name__ == "__main__":
    main(Path(sys.argv[1]), int(sys.argv[2]))
