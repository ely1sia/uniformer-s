"""Single-GPU check using synthetic clips. No datasets or checkpoint writes."""
from pathlib import Path

import torch
import torch.nn.functional as F

from slowfast.config.defaults import assert_and_infer_cfg, get_cfg
from slowfast.datasets.utils import pack_pathway_output
from slowfast.models import build_model
from slowfast.models.optimizer import construct_optimizer


def check(folder, expected_name, train=False):
    cfg = get_cfg()
    cfg.merge_from_file(str(folder / "config.yaml"))
    cfg = assert_and_infer_cfg(cfg)
    assert cfg.MODEL.MODEL_NAME == expected_name
    assert cfg.MODEL.NUM_CLASSES == 101
    assert (cfg.DATA.NUM_FRAMES, cfg.DATA.SAMPLING_RATE) == (3, 32)
    assert cfg.DATA.TRAIN_CROP_SIZE == cfg.DATA.TEST_CROP_SIZE == 224
    model = build_model(cfg)
    clip = torch.randn(3, 3, 224, 224, device="cuda")
    inputs = [x.unsqueeze(0) for x in pack_pathway_output(cfg, clip)]
    assert len(inputs) == 1 and inputs[0].shape == (1, 3, 3, 224, 224)
    model.eval()
    with torch.no_grad():
        logits = model(inputs)
    assert logits.shape == (1, 101) and torch.isfinite(logits).all()
    print(f"PASS {expected_name} forward: {tuple(logits.shape)}")
    if train:
        model.train()
        optimizer = construct_optimizer(model, cfg)
        optimizer.zero_grad()
        loss = F.cross_entropy(model(inputs), torch.tensor([0], device="cuda"))
        assert torch.isfinite(loss)
        loss.backward()
        for name, param in model.named_parameters():
            if param.requires_grad:
                assert param.grad is not None and torch.isfinite(param.grad).all(), name
        before = model.head.weight.detach().clone()
        optimizer.step()
        assert torch.isfinite(model.head.weight).all()
        assert not torch.equal(before, model.head.weight)
        print(f"PASS {expected_name} backward and AdamW step, loss={loss.item():.4f}")


if __name__ == "__main__":
    if not torch.cuda.is_available():
        raise RuntimeError("Run smoke.sh in the GPU training environment.")
    torch.manual_seed(6666)
    here = Path(__file__).resolve().parent
    check(here.parent / "uniformer_s3x32_ucf101_scratch", "Uniformer")
    check(here, "VideoSwinTiny", train=True)
