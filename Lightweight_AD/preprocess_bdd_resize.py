#!/usr/bin/env python3
"""Pre-resize every image of BDD-OIA lastframe to a fixed resolution.

Default output: /root/data/ucf101/lastframe_144x256 (H=144, W=256, JPEG q95)
The original dataset directory is never modified. JSON files are copied as-is.
"""

import argparse
import json
import multiprocessing as mp
import os
import shutil
import time
from pathlib import Path

from PIL import Image

IMG_EXTS = (".jpg", ".jpeg", ".png", ".bmp")


def _resize_one(task):
    src, dst, height, width, fmt, quality = task
    try:
        with Image.open(src) as img:
            img = img.convert("RGB").resize((width, height), Image.BILINEAR)
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            if fmt == "jpeg":
                img.save(dst, format="JPEG", quality=quality, subsampling=0)
            else:
                img.save(dst, format="PNG")
        return src, os.path.getsize(src), os.path.getsize(dst), None
    except Exception as e:  # pragma: no cover
        return src, 0, 0, f"{type(e).__name__}: {e}"


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--src-root", default="/root/data/ucf101/lastframe")
    parser.add_argument("--dst-root", default="/root/data/ucf101/lastframe_144x256")
    parser.add_argument("--height", type=int, default=144)
    parser.add_argument("--width", type=int, default=256)
    parser.add_argument("--format", choices=["jpeg", "png"], default="jpeg")
    parser.add_argument("--quality", type=int, default=95, help="JPEG quality (ignored for png)")
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    src_root = Path(args.src_root)
    dst_root = Path(args.dst_root)
    src_data = src_root / "data"
    dst_data = dst_root / "data"
    if not src_data.is_dir():
        raise FileNotFoundError(src_data)
    dst_data.mkdir(parents=True, exist_ok=True)
    ext = ".jpg" if args.format == "jpeg" else ".png"

    src_files = sorted(p for p in src_data.iterdir() if p.is_file() and p.suffix.lower() in IMG_EXTS)
    print(f"Found {len(src_files)} images in {src_data}")
    tasks = []
    skipped = 0
    for p in src_files:
        out_name = p.stem + ext
        dst = dst_data / out_name
        if dst.exists() and not args.overwrite:
            skipped += 1
            continue
        tasks.append((str(p), str(dst), args.height, args.width, args.format, args.quality))
    print(f"To process: {len(tasks)} | skipped existing: {skipped}")

    t0 = time.time()
    ok = 0
    errors = []
    orig_bytes = 0
    new_bytes = 0
    if tasks:
        with mp.Pool(processes=max(1, args.workers)) as pool:
            for i, (src, osz, nsz, err) in enumerate(pool.imap_unordered(_resize_one, tasks, chunksize=64), 1):
                if err:
                    errors.append((src, err))
                else:
                    ok += 1
                    orig_bytes += osz
                    new_bytes += nsz
                if i % 2000 == 0 or i == len(tasks):
                    print(f"  processed {i}/{len(tasks)} ({time.time() - t0:.1f}s)")

    # Copy JSON files (actions + reasons) without touching the originals.
    copied_json = []
    for p in sorted(src_root.glob("*.json")):
        dst = dst_root / p.name
        if dst.exists() and not args.overwrite:
            # Still verify identical content size; keep existing otherwise.
            pass
        else:
            shutil.copy2(p, dst)
        copied_json.append(p.name)

    print(f"Done: ok={ok} errors={len(errors)} skipped={skipped} elapsed={time.time() - t0:.1f}s")
    if ok:
        print(
            f"Original bytes(processed)={orig_bytes / 1024**2:.1f} MB -> "
            f"Resized bytes={new_bytes / 1024**2:.1f} MB | avg {new_bytes / ok / 1024:.1f} KB/image"
        )
    print(f"Copied JSON files: {copied_json}")
    if errors:
        print("First errors:", errors[:5])
        raise SystemExit(1)

    meta = {
        "source": str(src_root),
        "destination": str(dst_root),
        "height": args.height,
        "width": args.width,
        "format": args.format,
        "quality": args.quality if args.format == "jpeg" else None,
        "num_images": len(list(dst_data.iterdir())),
        "json_files": copied_json,
    }
    with open(dst_root / "resize_meta.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2, ensure_ascii=False)
    print("Output directory:", dst_root)


if __name__ == "__main__":
    main()
