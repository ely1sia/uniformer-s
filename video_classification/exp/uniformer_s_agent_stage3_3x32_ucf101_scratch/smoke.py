"""Single-GPU synthetic check. No dataset reads or checkpoint writes."""
from pathlib import Path

import torch
from torch.nn import functional as F

from slowfast.config.defaults import assert_and_infer_cfg, get_cfg
from slowfast.models import build_model
from slowfast.models.optimizer import construct_optimizer
from slowfast.models.uniformer import Attention, SABlock
from slowfast.models.uniformer_agent_stage3 import GlobalAgentAttention3D


def build(folder):
    cfg = get_cfg()
    cfg.merge_from_file(str(folder / "config.yaml"))
    cfg = assert_and_infer_cfg(cfg)
    torch.manual_seed(cfg.RNG_SEED)
    return cfg, build_model(cfg)


def main():
    here = Path(__file__).resolve().parent
    inputs = [torch.randn(2, 3, 3, 224, 224, device="cuda")]
    _, baseline = build(here.parent / "uniformer_s3x32_ucf101_scratch")
    assert all(type(b.attn) is Attention for b in baseline.blocks3)
    baseline.eval()
    with torch.no_grad():
        out = baseline(inputs)
    assert out.shape == (2, 101) and torch.isfinite(out).all()
    print("PASS UniFormer-S baseline")

    cfg, model = build(here)
    assert len(model.blocks3) == 8
    assert all(isinstance(b.attn, GlobalAgentAttention3D) for b in model.blocks3)
    assert all(type(b) is SABlock and type(b.attn) is Attention for b in model.blocks4)
    for name in ("blocks1", "blocks2", "blocks4"):
        assert [type(b) for b in getattr(model, name)] == [
            type(b) for b in getattr(baseline, name)
        ]
    del baseline
    shapes = []
    def record(module, args, output):
        shapes.append(tuple(output.shape))

    hooks = [b.attn.attn_drop.register_forward_hook(record) for b in model.blocks3]
    model.eval()
    with torch.no_grad():
        out = model(inputs)
    for hook in hooks:
        hook.remove()
    assert shapes == [(2, 5, 32, 392), (2, 5, 392, 32)] * 8, shapes
    assert out.shape == (2, 101) and torch.isfinite(out).all()
    print("PASS Stage 3 global attention, Stage 4 unchanged, output (2, 101)")

    model.train()
    optimizer = construct_optimizer(model, cfg)
    optimizer.zero_grad()
    loss = F.cross_entropy(model(inputs), torch.tensor([0, 1], device="cuda"))
    assert torch.isfinite(loss)
    loss.backward()
    for name, param in model.named_parameters():
        if param.requires_grad:
            assert param.grad is not None and torch.isfinite(param.grad).all(), name
    weight = model.blocks3[0].attn.to_agents.volume
    before = weight.detach().clone()
    optimizer.step()
    assert torch.isfinite(weight).all() and not torch.equal(before, weight)
    print(f"PASS Agent backward and AdamW update, loss={loss.item():.4f}")


if __name__ == "__main__":
    main()
