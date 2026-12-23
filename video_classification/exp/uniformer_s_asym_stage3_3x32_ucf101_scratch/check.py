"""Cloud GPU checks and paired inference benchmarks on synthetic inputs."""
import argparse
from pathlib import Path
from statistics import median

import torch
from torch.nn import functional as F

from slowfast.config.defaults import assert_and_infer_cfg, get_cfg
from slowfast.models import build_model
from slowfast.models.optimizer import construct_optimizer
from slowfast.models.uniformer import Attention
from slowfast.models.uniformer_asym_stage3 import AsymmetricAttention


def load(folder):
    cfg = get_cfg()
    cfg.merge_from_file(str(folder / "config.yaml"))
    cfg = assert_and_infer_cfg(cfg)
    torch.manual_seed(cfg.RNG_SEED)
    return cfg, build_model(cfg).eval()


def smoke(cfg, base, model, variant):
    stages = [(3, 8, 5, 32)] if variant == "A" else [(3, 8, 5, 16), (4, 3, 8, 32)]
    if variant == "A":
        assert all(type(b.attn) is Attention for b in model.blocks4)
    expected = set()
    compressed = []
    for stage, depth, heads, width in stages:
        blocks = getattr(model, f"blocks{stage}")
        assert len(blocks) == depth
        assert all(type(b.attn) is Attention for b in getattr(base, f"blocks{stage}"))
        for i, block in enumerate(blocks):
            a = block.attn
            assert isinstance(a, AsymmetricAttention)
            assert (a.num_heads, a.qk_head_dim, a.v_head_dim) == (heads, width, 64)
            assert a.widths == (heads * width, heads * width, heads * 64)
            assert a.scale == width ** -0.5
            compressed.append(block)
            for param in ("weight", "bias"):
                expected.add(f"blocks{stage}.{i}.attn.qkv.{param}")

    ref = base.state_dict()
    state = model.state_dict()
    assert ref.keys() == state.keys()
    changed = {k for k in ref if ref[k].shape != state[k].shape}
    assert changed == expected
    for key in ref.keys() - changed:
        assert torch.equal(ref[key], state[key]), key
    print(f"PASS variant {variant}: QKV dimensions and shared parameters")

    inputs = [torch.randn(2, 3, 3, 224, 224, device="cuda")]
    with torch.no_grad():
        for net in (base, model):
            logits = net(inputs)
            assert logits.shape == (2, 101) and torch.isfinite(logits).all()
    print("PASS both forward passes")
    model.train()
    opt = construct_optimizer(model, cfg)
    opt.zero_grad()
    loss = F.cross_entropy(model(inputs), torch.tensor([0, 1], device="cuda"))
    assert torch.isfinite(loss)
    loss.backward()
    for block in compressed:
        for grad in block.attn.qkv.weight.grad.split(block.attn.widths, dim=0):
            assert torch.isfinite(grad).all() and grad.abs().sum() > 0
    weights = [getattr(model, f"blocks{stage}")[0].attn.qkv.weight
               for stage, _, _, _ in stages]
    snapshots = [w.detach().clone() for w in weights]
    opt.step()
    for before, w in zip(snapshots, weights):
        assert torch.isfinite(w).all() and not torch.equal(before, w)
    print(f"PASS backward and AdamW update, loss={loss.item():.4f}")


@torch.no_grad()
def benchmark(base, model, args):
    print(torch.cuda.get_device_name(), torch.__version__, "AMP" if args.amp else "FP32")
    for batch in args.batch:
        inputs = [torch.randn(batch, 3, 3, 224, 224, device="cuda")]
        nets = [base, model]
        samples = [[], []]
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
                    samples[idx].append(start.elapsed_time(end) / args.iters)
        t0, t1 = map(median, samples)
        for name, ms in (("baseline", t0), (args.variant, t1)):
            print(f"batch={batch} {name}: {ms:.3f} ms/batch, {1000*batch/ms:.2f} clips/s")
        print(f"latency reduction: {100*(1-t1/t0):+.2f}%, speedup: {t0/t1:.3f}x")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["smoke", "benchmark"])
    parser.add_argument("--batch", type=int, nargs="+", default=[1, 32])
    parser.add_argument("--iters", type=int, default=50)
    parser.add_argument("--amp", action="store_true")
    parser.add_argument("--variant", choices=["A", "D"], default="A")
    args = parser.parse_args()
    if args.iters < 1 or min(args.batch) < 1:
        parser.error("batch sizes and iters must be positive")
    here = Path(__file__).resolve().parent
    _, base = load(here.parent / "uniformer_s3x32_ucf101_scratch")
    folder = here if args.variant == "A" else here.parent / "uniformer_s_asym_d_3x32_ucf101_scratch"
    cfg, model = load(folder)
    expected_name = {"A": "UniformerAsymStage3", "D": "UniformerAsymD"}[args.variant]
    assert cfg.MODEL.MODEL_NAME == expected_name
    print(f"Variant {args.variant}: {expected_name}")
    if args.mode == "smoke":
        smoke(cfg, base, model, args.variant)
    else:
        benchmark(base, model, args)
