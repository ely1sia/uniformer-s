import json
import os
import random
from pathlib import Path

import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms as T


CLASS_NAMES = ("forward", "stop", "left", "right")
# Horizontal flip swaps left/right action labels.
FLIP_SWAP_PAIRS = ((2, 3),)

DEFAULT_MEAN = (0.485, 0.456, 0.406)
DEFAULT_STD = (0.229, 0.224, 0.225)


class BDDOIADataset(Dataset):
    """BDD-OIA lastframe multi-label action dataset (4 binary actions)."""

    def __init__(
        self,
        data_root,
        split,
        image_size=(144, 256),
        train=False,
        filter_confuse=True,
        pre_resized=False,
        color_jitter=0.2,
        hue_jitter=0.05,
        hflip_prob=0.5,
        mean=DEFAULT_MEAN,
        std=DEFAULT_STD,
    ):
        assert split in ("train", "val", "test"), split
        self.data_root = Path(data_root)
        # image_size is (height, width), matching torchvision Resize.
        self.image_size = (int(image_size[0]), int(image_size[1]))
        self.split = split
        self.train = train
        self.hflip_prob = float(hflip_prob)
        self.pre_resized = bool(pre_resized)

        actions_json = self.data_root / f"{split}_25k_images_actions.json"
        if not actions_json.is_file():
            raise FileNotFoundError(f"Actions file not found: {actions_json}")
        with open(actions_json, "r", encoding="utf-8") as f:
            data = json.load(f)

        images = data["images"]
        annotations = data["annotations"]
        if len(images) != len(annotations):
            raise ValueError(
                f"{actions_json}: images ({len(images)}) and annotations ({len(annotations)}) lengths differ"
            )

        image_dir = self.data_root / "data"
        self.samples = []
        self.skipped_confuse = 0
        for img in images:
            idx = img["id"]
            ann = annotations[idx]
            cat = ann["category"]
            if filter_confuse and len(cat) > 4 and cat[4] != 0:
                self.skipped_confuse += 1
                continue
            path = image_dir / img["file_name"]
            if not path.is_file():
                raise FileNotFoundError(f"Missing image listed in {actions_json}: {path}")
            target = [float(cat[i]) for i in range(4)]
            self.samples.append((str(path), target))

        if not self.samples:
            raise RuntimeError(f"No samples found for split={split} in {actions_json}")

        if self.pre_resized:
            # Fail fast if the pre-resized image directory does not match config.
            first_path = self.samples[0][0]
            with Image.open(first_path) as _im:
                actual_wh = _im.size
            expected_wh = (self.image_size[1], self.image_size[0])  # (width, height)
            if actual_wh != expected_wh:
                raise ValueError(
                    f"pre_resized=True but {first_path} has size WxH={actual_wh}, expected {expected_wh}; "
                    "run preprocess_bdd_resize.py or disable pre_resized."
                )
            self.resize = None
        else:
            self.resize = T.Resize(self.image_size, interpolation=T.InterpolationMode.BILINEAR)
        jitter_list = []
        if train and color_jitter > 0:
            jitter_list = [
                T.ColorJitter(
                    brightness=color_jitter,
                    contrast=color_jitter,
                    saturation=color_jitter,
                    hue=hue_jitter,
                )
            ]
        self.color_jitter = T.Compose(jitter_list) if jitter_list else None
        self.to_tensor = T.ToTensor()
        self.normalize = T.Normalize(mean=list(mean), std=list(std))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        path, target = self.samples[index]
        img = Image.open(path).convert("RGB")
        if self.resize is not None:
            img = self.resize(img)
        if self.train and self.color_jitter is not None:
            img = self.color_jitter(img)
        if self.train and self.hflip_prob > 0 and random.random() < self.hflip_prob:
            img = T.functional.hflip(img)
            target = list(target)
            for a, b in FLIP_SWAP_PAIRS:
                target[a], target[b] = target[b], target[a]
        tensor = self.normalize(self.to_tensor(img))
        return tensor, torch.tensor(target, dtype=torch.float32)
