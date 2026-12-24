"""Synthetic CUDA checks for D + CGTD. No checkpoint or dataset access."""

import argparse
from pathlib import Path
from statistics import median

import torch
import torch.nn.functional as F

from slowfast.config.defaults import assert_and_infer_cfg, get_cfg
from slowfast.models import build_model
from slowfast.models.optimizer import construct_optimizer
from slowfast.models.uniformer import Mlp
from slowfast.models.uniformer_cgtd import CGTDFFN


def load(path):
    cfg = get_cfg()
    cfg.merge_from_file(str(path))
    cfg = assert_and_infer_cfg(cfg)
    torch.manual_seed(cfg.RNG_SEED)
    return cfg, build_model(cfg).eval()


@torch.no_grad()
def check_structure(base, model, h, k):
    assert len(model.blocks3) == 8 and len(model.blocks4) == 3
    assert all(isinstance(b.mlp, Mlp) for b in base.blocks3)
    assert all(isinstance(b.mlp, Mlp) for b in model.blocks4)
    for blocks, width in ((model.blocks3, 16), (model.blocks4, 32)):
        for block in blocks:
            assert (block.attn.qk_head_dim, block.attn.v_head_dim) == (width, 64)
    ref = base.state_dict()
    state = model.state_dict()
    assert ref.keys() == state.keys()
    for key in ref:
        if h == 960 and key.startswith("blocks3.") and ".mlp." in key:
            continue
        assert torch.equal(ref[key], state[key]), key

    x, y = torch.randn(2, 2, 196, 320, device="cuda").unbind(0)
    for block in model.blocks3:
        f = block.mlp
        assert isinstance(f, CGTDFFN) and f.diff_dim == k
        assert f.fc1.weight.shape == (h, 320) and f.fc2.weight.shape == (320, h)
        same = f(torch.cat((x, x), dim=1))
        expected = f.fc2(f.act(f.fc1(x)))
        assert torch.allclose(same, torch.cat((expected, expected), dim=1))
        left, right = f(torch.cat((x, y), dim=1)).chunk(2, dim=1)
        swapped = f(torch.cat((y, x), dim=1))
        assert torch.allclose(swapped, torch.cat((right, left), dim=1))
    print("PASS D attention, FFN dimensions, identical and swapped time steps")


def smoke(cfg, base, model, dims):
    check_structure(base, model, *dims)
    inputs = [torch.randn(2, 3, 3, 224, 224, device="cuda")]
    with torch.no_grad():
        for net in (base, model):
            logits = net(inputs)
            assert logits.shape == (2, 101) and torch.isfinite(logits).all()
    print("PASS D and CGTD forward")
    model.train()
    opt = construct_optimizer(model, cfg)
    opt.zero_grad()
    loss = F.cross_entropy(model(inputs), torch.tensor([0, 1], device="cuda"))
    assert torch.isfinite(loss)
    loss.backward()
    for block in model.blocks3:
        f = block.mlp
        for grad in (f.fc1.weight.grad[:f.diff_dim], f.fc2.weight.grad[:, :f.diff_dim]):
            assert torch.isfinite(grad).all() and grad.abs().sum() > 0
    weight = model.blocks3[0].mlp.fc1.weight
    before = weight.detach().clone()
    opt.step()
    assert torch.isfinite(weight).all() and not torch.equal(before, weight)
    print(f"PASS backward and AdamW update, loss={loss.item():.4f}")


@torch.no_grad()
def benchmark(base, model, args):
    nets = (base, model)
    print(torch.cuda.get_device_name(), torch.__version__, "AMP" if args.amp else "FP32")
    for batch in args.batch:
        inputs = [torch.randn(batch, 3, 3, 224, 224, device="cuda")]
        timings = [[], []]
        with torch.cuda.amp.autocast(enabled=args.amp):
            for net in nets:
                for _ in range(20):
                    net(inputs)
            torch.cuda.synchronize()
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            for i in range(6):
                for idx in ((0, 1) if i % 2 == 0 else (1, 0)):
                    start.record()
                    for _ in range(args.iters):
                        nets[idx](inputs)
                    end.record()
                    end.synchronize()
                    timings[idx].append(start.elapsed_time(end) / args.iters)
        t0, t1 = map(median, timings)
        for label, ms in (("D", t0), (model.__class__.__name__, t1)):
            print(f"batch={batch} {label}: {ms:.3f} ms/batch, {1000*batch/ms:.2f} clips/s")
        print(f"speedup vs D: {t0/t1:.3f}x")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["smoke", "benchmark"])
    parser.add_argument("config", type=Path)
    parser.add_argument("--batch", type=int, nargs="+", default=[1, 32])
    parser.add_argument("--iters", type=int, default=50)
    parser.add_argument("--amp", action="store_true")
    args = parser.parse_args()
    if min(args.batch) < 1 or args.iters < 1:
        parser.error("Batch sizes and iteration count must be positive")
    _, base = load(args.config.parent.parent / "uniformer_s_asym_d_3x32_ucf101_scratch/config.yaml")
    cfg, model = load(args.config)
    dims = {"UniformerDCGTDA": (1280, 320), "UniformerDCGTDC": (960, 160)}[cfg.MODEL.MODEL_NAME]
    for net in (base, model):
        print(net.__class__.__name__, "parameters", sum(p.numel() for p in net.parameters()))
    if args.mode == "smoke":
        smoke(cfg, base, model, dims)
    else:
        benchmark(base, model, args)
