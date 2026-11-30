"""Precompute anatomical lung segmentation with apical preservation.

Precomputes 224x224 segmented PNGs into a dedicated directory so that training
data loaders can perform instantaneous zero-latency in-memory data loading.
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
import csv
from pathlib import Path
import time

import cv2
import numpy as np

from tb_detection_model.data.lung_segmentation import segment_lung_fields


def _process_single_image(
    args: tuple[Path, Path, int]
) -> tuple[str, bool]:
    src_path, dst_path, target_size = args
    if dst_path.exists():
        return str(dst_path), True

    img = cv2.imread(str(src_path), cv2.IMREAD_GRAYSCALE)
    if img is None:
        img = np.full((target_size, target_size), 128, dtype=np.uint8)

    seg_res = segment_lung_fields(
        img,
        preserve_apices=True,
        remove_artifacts=True,
        target_size=(target_size, target_size),
    )
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(dst_path), seg_res.segmented_image)
    return str(dst_path), True


def precompute_dataset(
    src_dir: str = "data/processed_nih_mont_to_shenzhen",
    dst_dir: str = "data/segmented_nih_mont_to_shenzhen",
    target_size: int = 224,
    max_workers: int = 16,
) -> None:
    src_path = Path(src_dir)
    dst_path = Path(dst_dir)
    dst_path.mkdir(parents=True, exist_ok=True)

    manifest_in = src_path / "manifest.csv"
    manifest_out = dst_path / "manifest.csv"

    records = []
    with open(manifest_in, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            records.append(row)

    print(f"Precomputing lung segmentations for {len(records)} images...")
    tasks = []
    for rec in records:
        in_img = src_path / rec["filename"]
        out_img = dst_path / rec["filename"]
        tasks.append((in_img, out_img, target_size))

    t0 = time.time()
    with ProcessPoolExecutor(max_workers=max_workers) as pool:
        results = list(pool.map(_process_single_image, tasks, chunksize=64))

    elapsed = time.time() - t0
    print(
        f"Completed {len(results)} images in {elapsed:.2f}s "
        f"({elapsed / len(results) * 1000:.2f}ms/image)"
    )

    # Copy manifest
    with open(manifest_in, "r", encoding="utf-8") as f_in, open(
        manifest_out, "w", encoding="utf-8"
    ) as f_out:
        f_out.write(f_in.read())

    print(f"Segmented dataset ready at: {dst_path}")


if __name__ == "__main__":
    precompute_dataset()
