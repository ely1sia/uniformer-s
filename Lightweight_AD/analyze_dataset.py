"""Dataset analysis for BDD-OIA lastframe actions (read-only statistics)."""

import argparse
import collections
import json
import os
import random
from pathlib import Path

from PIL import Image, ImageDraw

CLASS_NAMES = ("forward", "stop", "left", "right")


def analyze_split(root, split, filter_confuse=True, image_dir="data"):
    actions_path = root / f"{split}_25k_images_actions.json"
    with open(actions_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    images = data["images"]
    annotations = data["annotations"]
    dir_path = root / image_dir
    pos = [0] * 4
    valid = 0
    confuse = 0
    missing = 0
    bad_values = 0
    combos = collections.Counter()
    for img in images:
        cat = annotations[img["id"]]["category"]
        if any(int(x) not in (0, 1) for x in cat):
            bad_values += 1
        if len(cat) > 4 and cat[4] != 0:
            confuse += 1
            if filter_confuse:
                continue
        if not (dir_path / img["file_name"]).is_file():
            missing += 1
        target = [int(cat[i]) for i in range(4)]
        valid += 1
        combos[tuple(target)] += 1
        for i in range(4):
            pos[i] += target[i]
    return {
        "split": split,
        "json_samples": len(images),
        "usable_samples": valid,
        "confuse_samples": confuse,
        "missing_images": missing,
        "invalid_label_values": bad_values,
        "positive_counts": pos,
        "positive_ratios": [round(x / max(valid, 1), 4) for x in pos],
        "mean_positive_labels": round(sum(pos) / max(valid, 1), 4),
        "top_combinations": [
            {"labels": list(c), "count": n} for c, n in combos.most_common(5)
        ],
    }


def make_visual_grid(root, split, n, out_path, seed=0):
    with open(root / f"{split}_25k_images_actions.json", "r", encoding="utf-8") as f:
        data = json.load(f)
    images = data["images"]
    ann = data["annotations"]
    entries = [im for im in images if len(ann[im["id"]]["category"]) == 4 or ann[im["id"]]["category"][4] == 0]
    random.Random(seed).shuffle(entries)
    entries = entries[:n]
    tw, th = 256, 144
    cols = min(4, max(1, n))
    rows = (len(entries) + cols - 1) // cols
    grid = Image.new("RGB", (cols * tw, rows * (th + 24)), "white")
    draw = ImageDraw.Draw(grid)
    for k, im in enumerate(entries):
        img = Image.open(root / "data" / im["file_name"]).convert("RGB").resize((tw, th))
        x, y = (k % cols) * tw, (k // cols) * (th + 24)
        grid.paste(img, (x, y))
        c = ann[im["id"]]["category"][:4]
        names = ",".join(name for name, v in zip(CLASS_NAMES, c) if v)
        draw.text((x + 4, y + th + 4), f"{im['file_name']} | {names}", fill="black")
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    grid.save(out_path)
    return out_path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", default="/root/data/ucf101/lastframe")
    parser.add_argument("--out", default=None)
    parser.add_argument("--visualize", type=int, default=0)
    parser.add_argument("--vis-out", default="experiments/dataset_samples.png")
    args = parser.parse_args()
    root = Path(args.data_root)
    stats = [analyze_split(root, s, filter_confuse=True) for s in ("train", "val", "test")]
    # Global unreferenced files across all splits (not per split).
    referenced = set()
    for split in ("train", "val", "test"):
        with open(root / f"{split}_25k_images_actions.json", "r", encoding="utf-8") as f:
            data = json.load(f)
        referenced.update(im["file_name"] for im in data["images"])
    data_dir = root / "data"
    unreferenced = 0
    if data_dir.is_dir():
        all_files = {p.name for p in data_dir.iterdir() if p.is_file()}
        unreferenced = len(all_files - referenced)
    for st in stats:
        st["unreferenced_files_in_data_dir_global"] = unreferenced
    print(json.dumps(stats, indent=2, ensure_ascii=False))
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(stats, f, indent=2, ensure_ascii=False)
    if args.visualize > 0:
        out = make_visual_grid(root, "train", args.visualize, args.vis_out)
        print("visualization saved to", out)


if __name__ == "__main__":
    main()
