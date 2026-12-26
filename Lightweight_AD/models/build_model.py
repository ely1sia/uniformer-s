import torch
import torch.nn as nn

try:
    import torchvision.models as tv_models
except Exception:  # pragma: no cover
    tv_models = None

try:
    import timm
except Exception:  # pragma: no cover
    timm = None

from .backbone_uniformer import UniFormer
from .backbone_uniformer_light import UniFormer_Light


MODEL_NAMES = (
    "deit_192",
    "deit_256",
    "deit_320",
    "deit_384",
    "mobilenetv3_large_100",
    "densenet121",
    "resnet18",
    "resnet34",
    "uniformer_xxs",
    "uniformer_xs",
    "uniformer_small",
    "swin_t",
)

DEIT_CONFIGS = {
    "deit_192": (192, 3),
    "deit_256": (256, 4),
    "deit_320": (320, 5),
    "deit_384": (384, 6),
}


class SingleOutputWrapper(nn.Module):
    """UniFormer_Light returns (head, head_cls) in training mode; keep the main head logits."""

    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, x):
        out = self.model(x)
        if isinstance(out, (tuple, list)):
            return out[0]
        return out


def _build_deit(name, num_classes, image_size, drop_path):
    if timm is None:
        raise RuntimeError("timm is required for DeiT models")
    from timm.models.vision_transformer import VisionTransformer

    embed_dim, num_heads = DEIT_CONFIGS[name]
    return VisionTransformer(
        img_size=(int(image_size[0]), int(image_size[1])),
        patch_size=16,
        in_chans=3,
        num_classes=num_classes,
        embed_dim=embed_dim,
        depth=12,
        num_heads=num_heads,
        mlp_ratio=4.0,
        qkv_bias=True,
        drop_rate=0.0,
        attn_drop_rate=0.0,
        drop_path_rate=float(drop_path),
    )


def _build_uniformer_small(num_classes, image_size, drop_path):
    from functools import partial

    return UniFormer(
        depth=[3, 4, 8, 3],
        img_size=(int(image_size[0]), int(image_size[1])),
        in_chans=3,
        num_classes=num_classes,
        embed_dim=[64, 128, 320, 512],
        head_dim=64,
        mlp_ratio=4,
        qkv_bias=True,
        norm_layer=partial(nn.LayerNorm, eps=1e-6),
        drop_path_rate=float(drop_path),
    )


def _build_uniformer_xxs(num_classes, image_size, drop_path):
    model = UniFormer_Light(
        depth=[2, 5, 8, 2],
        conv_stem=True,
        prune_ratio=[[], [], [1, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5], [0.5, 0.5]],
        trade_off=[[], [], [1, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5], [0.5, 0.5]],
        embed_dim=[56, 112, 224, 448],
        head_dim=28,
        mlp_ratio=[3, 3, 3, 3],
        qkv_bias=True,
        num_classes=num_classes,
        drop_path_rate=float(drop_path),
    )
    return SingleOutputWrapper(model)


def _build_uniformer_xs(num_classes, image_size, drop_path):
    model = UniFormer_Light(
        depth=[3, 5, 9, 3],
        conv_stem=True,
        prune_ratio=[[], [], [1, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5], [0.5, 0.5, 0.5]],
        trade_off=[[], [], [1, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5], [0.5, 0.5, 0.5]],
        embed_dim=[64, 128, 256, 512],
        head_dim=32,
        mlp_ratio=[3, 3, 3, 3],
        qkv_bias=True,
        num_classes=num_classes,
        drop_path_rate=float(drop_path),
    )
    return SingleOutputWrapper(model)


def build_model(model_name, num_classes=4, image_size=(144, 256), drop_path=0.1):
    """Build a randomly initialized model; never loads pretrained weights."""
    if model_name not in MODEL_NAMES:
        raise ValueError(f"Unknown model {model_name}. Available: {list(MODEL_NAMES)}")
    h, w = int(image_size[0]), int(image_size[1])

    if model_name in DEIT_CONFIGS:
        return _build_deit(model_name, num_classes, (h, w), drop_path)

    if model_name == "uniformer_small":
        return _build_uniformer_small(num_classes, (h, w), drop_path)
    if model_name == "uniformer_xxs":
        return _build_uniformer_xxs(num_classes, (h, w), drop_path)
    if model_name == "uniformer_xs":
        return _build_uniformer_xs(num_classes, (h, w), drop_path)

    if model_name == "mobilenetv3_large_100":
        if timm is None:
            raise RuntimeError("timm is required for mobilenetv3_large_100")
        return timm.create_model(model_name, pretrained=False, num_classes=num_classes)

    if tv_models is None:
        raise RuntimeError("torchvision is required for CNN models")
    if model_name == "resnet18":
        model = tv_models.resnet18(weights=None)
        model.fc = nn.Linear(model.fc.in_features, num_classes)
        return model
    if model_name == "resnet34":
        model = tv_models.resnet34(weights=None)
        model.fc = nn.Linear(model.fc.in_features, num_classes)
        return model
    if model_name == "densenet121":
        model = tv_models.densenet121(weights=None)
        model.classifier = nn.Linear(model.classifier.in_features, num_classes)
        return model
    if model_name == "swin_t":
        # torchvision Swin-T supports 256x144 non-square inputs directly and is random-init here.
        try:
            return tv_models.swin_t(
                weights=None,
                num_classes=num_classes,
                stochastic_depth_prob=float(drop_path),
            )
        except TypeError:
            return tv_models.swin_t(weights=None, num_classes=num_classes)

    raise ValueError(model_name)
