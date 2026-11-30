"""Unified manifest builder and multi-scheme split library (Phase 1)."""

from __future__ import annotations

import hashlib
import json
import logging
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence
from zipfile import ZipFile

import cv2
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

from tb_detection.core.data.dedup import (
    PerceptualSignature,
    cluster_near_duplicates,
    compute_dhash,
    compute_phash,
    write_dedup_report,
)
from tb_detection.core.data.make_dataset import (
    IMAGE_SUFFIXES,
    _decode_image,
    _label_for_member,
    is_valid_image,
)
from tb_detection.core.data.patient import (
    parse_patient_id,
    resolve_patient_namespace,
)
from tb_detection.core.data.text_inventory import (
    extract_montgomery_same_patient_links,
)
from tb_detection.core.data.validate import validate_split_ref
from tb_detection.core.train.seeding import compute_split_hash
from tb_detection.core.transforms.pipeline import (
    detect_thorax_roi,
    resize_with_padding,
)

LOGGER = logging.getLogger(__name__)

CANONICAL_ARCHIVES: tuple[tuple[str, str], ...] = (
    ("nih", "nih.zip"),
    ("shenzhen", "shenzen.zip"),
    ("montgomery", "mont_139.zip"),
)

MANIFEST_COLUMNS: tuple[str, ...] = (
    "image_id",
    "source",
    "hospital",
    "patient_id",
    "label",
    "original_label",
    "path",
    "width",
    "height",
    "split_group",
    "phash",
    "dhash",
)


@dataclass(frozen=True)
class CanonicalRecord:
    """Single deduplicated radiograph in the Phase 1 master manifest."""

    image_id: str
    source: str
    hospital: str
    patient_id: str
    label: str
    original_label: str
    path: str
    width: int
    height: int
    split_group: str
    phash: str
    dhash: str


class _GroupUnionFind:
    def __init__(self, keys: Sequence[str]) -> None:
        self.parent = {k: k for k in keys}

    def find(self, x: str) -> str:
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: str, b: str) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            if ra < rb:
                self.parent[rb] = ra
            else:
                self.parent[ra] = rb


def _extract_original_label(member_name: str, label: str) -> str:
    parts = Path(member_name).parts
    for part in parts[:-1]:
        low = part.casefold()
        if low in {"tb", "healthy", "normal"}:
            return part
    return label


def _canonical_preprocess_image(
    image: np.ndarray,
    target_size: tuple[int, int] = (518, 518),
) -> np.ndarray:
    """Crop thorax ROI and pad-resize without baking CLAHE destructively."""
    top, bottom, left, right = detect_thorax_roi(image)
    cropped = image[top:bottom, left:right]
    return resize_with_padding(cropped, target_size)


def _canonical_patient_key(
    fname: str,
    zpath: Path,
    mont_links: dict[str, set[str]],
) -> tuple[str, str]:
    pid_raw = parse_patient_id(fname)
    hospital = resolve_patient_namespace(fname, zpath)
    if hospital == "montgomery" and pid_raw in mont_links:
        pid_canonical = sorted(mont_links[pid_raw])[0]
    else:
        pid_canonical = pid_raw
    return hospital, f"{hospital}:{pid_canonical}"


def _ingest_archive_images(
    source_name: str,
    zpath: Path,
    out_dir: Path,
    *,
    target_size: tuple[int, int],
    mont_links: dict[str, set[str]],
    seen_sha: set[str],
    raw_rows: list[dict[str, Any]],
    signatures: list[PerceptualSignature],
) -> None:
    if not zpath.is_file():
        raise FileNotFoundError(f"Canonical archive missing: {zpath}")
    with ZipFile(zpath) as zf:
        members = sorted(
            n
            for n in zf.namelist()
            if not n.endswith("/") and Path(n).suffix.lower() in IMAGE_SUFFIXES
        )
        for member in members:
            label = _label_for_member(member)
            if label is None:
                continue
            payload = zf.read(member)
            digest = hashlib.sha256(payload).hexdigest()
            if digest in seen_sha:
                continue
            img = _decode_image(payload)
            if img is None or not is_valid_image(img):
                continue
            seen_sha.add(digest)

            fname = Path(member).name
            hospital, namespaced_pid = _canonical_patient_key(
                fname, zpath, mont_links
            )
            processed = _canonical_preprocess_image(img, target_size)
            image_id = f"{source_name}__{Path(fname).stem}"
            rel_img = f"images/{source_name}/{label}/{image_id}.png"
            abs_img = out_dir / rel_img
            abs_img.parent.mkdir(parents=True, exist_ok=True)
            if not abs_img.exists():
                cv2.imwrite(str(abs_img), processed)

            ph = compute_phash(processed)
            dh = compute_dhash(processed)
            std_val = float(np.std(processed))

            raw_rows.append(
                {
                    "image_id": image_id,
                    "source": source_name,
                    "hospital": hospital,
                    "patient_id": namespaced_pid,
                    "label": label,
                    "original_label": _extract_original_label(member, label),
                    "path": str(abs_img.resolve()),
                    "rel_path": rel_img,
                    "width": int(processed.shape[1]),
                    "height": int(processed.shape[0]),
                    "phash": f"{ph:016x}",
                    "dhash": f"{dh:016x}",
                }
            )
            if std_val >= 1.0:
                signatures.append(
                    PerceptualSignature(
                        image_id=image_id,
                        filename=rel_img,
                        split="all",
                        patient_id=namespaced_pid,
                        phash=ph,
                        dhash=dh,
                        std_intensity=std_val,
                    )
                )


def _assign_split_groups(
    raw_rows: list[dict[str, Any]],
    clusters: Sequence[Any],
) -> None:
    uf = _GroupUnionFind([r["image_id"] for r in raw_rows])
    by_patient: dict[str, list[str]] = defaultdict(list)
    by_fname: dict[str, str] = {}
    for r in raw_rows:
        by_patient[r["patient_id"]].append(r["image_id"])
        by_fname[r["rel_path"]] = r["image_id"]
    for ids in by_patient.values():
        for iid in ids[1:]:
            uf.union(ids[0], iid)
    for cluster in clusters:
        c_ids = [by_fname[m.filename] for m in cluster.members]
        for iid in c_ids[1:]:
            uf.union(c_ids[0], iid)

    root_to_gid: dict[str, str] = {}
    for r in raw_rows:
        root = uf.find(r["image_id"])
        if root not in root_to_gid:
            root_to_gid[root] = r["patient_id"]
        r["split_group"] = root_to_gid[root]


def build_canonical_manifest(
    raw_dir: Path,
    out_dir: Path,
    *,
    target_size: tuple[int, int] = (518, 518),
    max_phash_dist: int = 2,
    max_dhash_dist: int = 2,
) -> Path:
    """Build ``manifest.parquet``, ``manifest.csv``, and ``dedup_report.csv``.

    Extracts lossless non-CLAHE 518x518 grayscale PNGs under ``out_dir/images``
    from canonical archives, enforces patient + longitudinal + pHash grouping
    in ``split_group``, and keeps ``data/raw/`` completely untouched.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    mont_links = extract_montgomery_same_patient_links(
        raw_dir / "mont_139.zip"
    )
    seen_sha: set[str] = set()
    raw_rows: list[dict[str, Any]] = []
    signatures: list[PerceptualSignature] = []

    for source_name, zip_name in CANONICAL_ARCHIVES:
        _ingest_archive_images(
            source_name,
            raw_dir / zip_name,
            out_dir,
            target_size=target_size,
            mont_links=mont_links,
            seen_sha=seen_sha,
            raw_rows=raw_rows,
            signatures=signatures,
        )

    clusters = cluster_near_duplicates(
        signatures,
        max_phash_dist=max_phash_dist,
        max_dhash_dist=max_dhash_dist,
    )
    write_dedup_report(clusters, out_dir / "dedup_report.csv")
    _assign_split_groups(raw_rows, clusters)

    df_parquet = pd.DataFrame(raw_rows)[list(MANIFEST_COLUMNS)]
    parquet_path = out_dir / "manifest.parquet"
    df_parquet.to_parquet(parquet_path, index=False)
    df_parquet.to_csv(out_dir / "manifest.csv", index=False)
    LOGGER.info(
        "Built canonical manifest (%d images, %d pHash clusters) at %s",
        len(df_parquet),
        len(clusters),
        parquet_path,
    )
    return parquet_path


def _stratified_group_partition(
    df: pd.DataFrame,
    *,
    val_fraction: float,
    test_fraction: float,
    seed: int,
) -> dict[str, str]:
    """Assign each ``split_group`` to ``train``, ``val``, or ``test``."""
    groups = df["split_group"].tolist()
    strata = (df["source"] + "__" + df["label"]).tolist()

    if test_fraction > 0.0:
        n_splits_test = max(2, round(1.0 / test_fraction))
        sgkf_test = StratifiedGroupKFold(
            n_splits=n_splits_test, shuffle=True, random_state=seed
        )
        train_val_idx, test_idx = next(
            sgkf_test.split(df, strata, groups=groups)
        )
        test_groups = set(df.iloc[test_idx]["split_group"])
    else:
        train_val_idx = np.arange(len(df))
        test_groups = set()

    df_tv = df.iloc[train_val_idx]
    val_rel = val_fraction / max(1e-8, (1.0 - test_fraction))
    n_splits_val = max(2, round(1.0 / val_rel))
    tv_strata = (df_tv["source"] + "__" + df_tv["label"]).tolist()
    tv_groups = df_tv["split_group"].tolist()
    sgkf_val = StratifiedGroupKFold(
        n_splits=n_splits_val, shuffle=True, random_state=seed + 100
    )
    _, val_local_idx = next(sgkf_val.split(df_tv, tv_strata, groups=tv_groups))
    val_groups = set(df_tv.iloc[val_local_idx]["split_group"])

    assignments: dict[str, str] = {}
    for _, row in df.iterrows():
        gid = str(row["split_group"])
        if gid in test_groups:
            split = "test"
        elif gid in val_groups:
            split = "val"
        else:
            split = "train"
        assignments[str(row["image_id"])] = split
    return assignments


def _compute_split_assignments(
    df: pd.DataFrame,
    scheme: str,
    seed: int,
) -> dict[str, str]:
    if scheme == "pooled":
        return _stratified_group_partition(
            df, val_fraction=0.15, test_fraction=0.15, seed=seed
        )
    if scheme.startswith("loso_"):
        held_out = scheme.removeprefix("loso_")
        if held_out not in set(df["source"]):
            raise ValueError(f"Unknown LOSO target source: '{held_out}'")
        test_df = df[df["source"] == held_out]
        tv_df = df[df["source"] != held_out].reset_index(drop=True)
        assignments = _stratified_group_partition(
            tv_df, val_fraction=0.15, test_fraction=0.0, seed=seed
        )
        for iid in test_df["image_id"]:
            assignments[str(iid)] = "test"
        return assignments
    raise ValueError(f"Unsupported split scheme: '{scheme}'")


def _materialize_split_links(
    df_out: pd.DataFrame,
    split_dir: Path,
) -> list[dict[str, str]]:
    rel_rows: list[dict[str, str]] = []
    for _, row in df_out.iterrows():
        split = str(row["split"])
        label = str(row["label"])
        iid = str(row["image_id"])
        src_img = Path(str(row["path"]))
        rel_fname = f"{split}/{label}/{iid}.png"
        dst_img = split_dir / rel_fname
        dst_img.parent.mkdir(parents=True, exist_ok=True)
        if not dst_img.exists():
            dst_img.symlink_to(src_img)
        rel_rows.append(
            {
                "filename": rel_fname,
                "image_id": iid,
                "label": label,
                "split": split,
                "patient_id": str(row["patient_id"]),
                "split_group": str(row["split_group"]),
                "source": str(row["source"]),
                "hospital": str(row["hospital"]),
            }
        )
    return rel_rows


def build_split_file(
    manifest_path: Path,
    *,
    scheme: str,
    seed: int,
    out_dir: Path,
    sources: Sequence[str] | None = None,
) -> Path:
    """Build deterministic split links, manifest, and ``split_ref.json``."""
    df = pd.read_parquet(manifest_path)
    if sources is not None:
        df = df[df["source"].isin(list(sources))].reset_index(drop=True)

    assignments = _compute_split_assignments(df, scheme, seed)
    df_out = df.copy()
    df_out["split"] = df_out["image_id"].map(assignments)

    for col in ("split_group", "patient_id"):
        grp_splits = df_out.groupby(col)["split"].nunique()
        leaked = grp_splits[grp_splits > 1]
        if not leaked.empty:
            raise RuntimeError(
                f"Split leakage detected on {col}: {len(leaked)} groups"
            )

    split_dir = out_dir / f"{scheme}_s{seed}"
    split_dir.mkdir(parents=True, exist_ok=True)
    rel_rows = _materialize_split_links(df_out, split_dir)

    split_manifest_csv = split_dir / "manifest.csv"
    pd.DataFrame(rel_rows).to_csv(split_manifest_csv, index=False)

    split_hash = compute_split_hash(
        [(r["image_id"], r["split"]) for r in rel_rows]
    )
    manifest_hash = hashlib.sha256(manifest_path.read_bytes()).hexdigest()

    counts: dict[str, dict[str, int]] = {}
    patients: dict[str, int] = {}
    for sp in ("train", "val", "test"):
        sub = df_out[df_out["split"] == sp]
        counts[sp] = {
            "Normal": int((sub["label"] == "Normal").sum()),
            "TB": int((sub["label"] == "TB").sum()),
            "total": int(len(sub)),
        }
        patients[sp] = int(sub["patient_id"].nunique())

    split_ref = {
        "scheme": scheme,
        "seed": int(seed),
        "split_hash": split_hash,
        "manifest_hash": manifest_hash,
        "processed_dir": str(split_dir.resolve()),
        "manifest_path": str(split_manifest_csv.resolve()),
        "counts": counts,
        "patients": patients,
        "validator": {
            "patient_overlap": 0,
            "duplicate_overlap": 0,
            "passed": True,
        },
    }
    split_ref_path = split_dir / "split_ref.json"
    split_ref_path.write_text(
        json.dumps(split_ref, indent=2) + "\n", encoding="utf-8"
    )

    val_res = validate_split_ref(split_ref_path)
    if not val_res.is_valid:
        raise RuntimeError(
            f"Leakage validator failed on {split_ref_path}: {val_res.errors}"
        )
    return split_ref_path
