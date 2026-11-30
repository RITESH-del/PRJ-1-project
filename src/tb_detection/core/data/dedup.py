"""Perceptual hashing and near-duplicate cross-split leakage detection."""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence

import cv2
import numpy as np

_POPCOUNT_LUT = np.array(
    [bin(i).count("1") for i in range(256)], dtype=np.uint8
)


@dataclass(frozen=True)
class PerceptualSignature:
    """Dual 64-bit pHash and dHash fingerprint for a grayscale image."""

    image_id: str
    filename: str
    split: str
    patient_id: str
    phash: int
    dhash: int
    std_intensity: float


@dataclass(frozen=True)
class DuplicateCluster:
    """Cluster of near-duplicate images across one or more splits."""

    cluster_id: int
    representative: str
    members: tuple[PerceptualSignature, ...]
    splits: tuple[str, ...]

    @property
    def crosses_splits(self) -> bool:
        """Return True when cluster members span more than one split."""
        return len(set(self.splits)) > 1


def compute_dhash(image: np.ndarray, hash_size: int = 8) -> int:
    """Compute 64-bit difference hash (dHash) from a 2D grayscale image."""
    if image.ndim == 3:
        image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    resized = cv2.resize(
        image,
        (hash_size + 1, hash_size),
        interpolation=cv2.INTER_AREA,
    )
    diff = resized[:, 1:] > resized[:, :-1]
    return _bool_matrix_to_int(diff)


def compute_phash(
    image: np.ndarray,
    hash_size: int = 8,
    highfreq_factor: int = 4,
) -> int:
    """Compute 64-bit DCT perceptual hash (pHash) from a 2D grayscale image."""
    if image.ndim == 3:
        image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    img_size = hash_size * highfreq_factor
    resized = cv2.resize(
        image,
        (img_size, img_size),
        interpolation=cv2.INTER_AREA,
    ).astype(np.float32)
    dct = cv2.dct(resized)
    dct_low = dct[:hash_size, :hash_size]
    ac_vals = dct_low.flatten()[1:]
    med = float(np.median(ac_vals)) if ac_vals.size > 0 else 0.0
    bits = dct_low > med
    return _bool_matrix_to_int(bits)


def _bool_matrix_to_int(bits: np.ndarray) -> int:
    """Pack a boolean 2D array into an unsigned integer bitmask."""
    flat = bits.flatten()
    value = 0
    for bit in flat:
        value = (value << 1) | int(bool(bit))
    return value


def hamming_distance(hash_a: int, hash_b: int) -> int:
    """Return Hamming distance between two integer perceptual hashes."""
    return int((hash_a ^ hash_b).bit_count())


def compute_image_signature(
    image_path: Path,
    *,
    image_id: str,
    filename: str,
    split: str,
    patient_id: str,
) -> PerceptualSignature | None:
    """Decode PNG/image and compute pHash + dHash if image has signal."""
    image = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)
    if image is None or image.size == 0:
        return None
    std_val = float(np.std(image))
    if std_val < 1.0:
        return None
    return PerceptualSignature(
        image_id=image_id,
        filename=filename,
        split=split,
        patient_id=patient_id,
        phash=compute_phash(image),
        dhash=compute_dhash(image),
        std_intensity=std_val,
    )


def are_near_duplicates(
    sig_a: PerceptualSignature,
    sig_b: PerceptualSignature,
    *,
    max_phash_dist: int = 2,
    max_dhash_dist: int = 2,
) -> bool:
    """Return True if both pHash and dHash lie within Hamming thresholds."""
    p_dist = hamming_distance(sig_a.phash, sig_b.phash)
    if p_dist > max_phash_dist:
        return False
    d_dist = hamming_distance(sig_a.dhash, sig_b.dhash)
    return d_dist <= max_dhash_dist


class _UnionFind:
    def __init__(self, n: int) -> None:
        self.parent = list(range(n))

    def find(self, x: int) -> int:
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            if ra < rb:
                self.parent[rb] = ra
            else:
                self.parent[ra] = rb


def _hamming_vector(target: int, arr: np.ndarray) -> np.ndarray:
    xor = np.bitwise_xor(arr, np.uint64(target))
    byte_view = xor.view(np.uint8).reshape(-1, 8)
    return _POPCOUNT_LUT[byte_view].sum(axis=1)


def cluster_near_duplicates(
    signatures: Sequence[PerceptualSignature],
    *,
    max_phash_dist: int = 2,
    max_dhash_dist: int = 2,
) -> list[DuplicateCluster]:
    """Group near-duplicate signatures into connected clusters (>=2 items)."""
    n = len(signatures)
    if n < 2:
        return []

    uf = _UnionFind(n)
    phashes = np.array([s.phash for s in signatures], dtype=np.uint64)
    dhashes = np.array([s.dhash for s in signatures], dtype=np.uint64)

    for i in range(n - 1):
        p_dists = _hamming_vector(int(phashes[i]), phashes[i + 1 :])
        cand = np.where(p_dists <= max_phash_dist)[0]
        if cand.size == 0:
            continue
        d_dists = _hamming_vector(int(dhashes[i]), dhashes[i + 1 + cand])
        matched = cand[d_dists <= max_dhash_dist]
        for offset in matched:
            uf.union(i, i + 1 + int(offset))

    grouped: dict[int, list[PerceptualSignature]] = {}
    for idx, sig in enumerate(signatures):
        grouped.setdefault(uf.find(idx), []).append(sig)

    clusters: list[DuplicateCluster] = []
    cid = 1
    for root in sorted(grouped):
        members = grouped[root]
        if len(members) < 2:
            continue
        sorted_members = tuple(sorted(members, key=lambda s: s.filename))
        splits = tuple(sorted({m.split for m in sorted_members}))
        clusters.append(
            DuplicateCluster(
                cluster_id=cid,
                representative=sorted_members[0].filename,
                members=sorted_members,
                splits=splits,
            )
        )
        cid += 1
    return clusters


def find_cross_split_duplicates(
    signatures: Sequence[PerceptualSignature],
    *,
    max_phash_dist: int = 2,
    max_dhash_dist: int = 2,
) -> list[DuplicateCluster]:
    """Return near-duplicate clusters whose members span multiple splits."""
    clusters = cluster_near_duplicates(
        signatures,
        max_phash_dist=max_phash_dist,
        max_dhash_dist=max_dhash_dist,
    )
    return [c for c in clusters if c.crosses_splits]


def write_dedup_report(
    clusters: Iterable[DuplicateCluster],
    output_path: Path,
) -> Path:
    """Write ``dedup_report.csv`` summarizing all near-duplicate clusters."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "cluster_id",
        "crosses_splits",
        "image_id",
        "filename",
        "split",
        "phash_hex",
        "dhash_hex",
        "phash_dist_to_rep",
        "dhash_dist_to_rep",
    ]
    with output_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for cluster in clusters:
            rep = cluster.members[0]
            for member in cluster.members:
                writer.writerow(
                    {
                        "cluster_id": cluster.cluster_id,
                        "crosses_splits": str(cluster.crosses_splits).lower(),
                        "image_id": member.image_id,
                        "filename": member.filename,
                        "split": member.split,
                        "phash_hex": f"{member.phash:016x}",
                        "dhash_hex": f"{member.dhash:016x}",
                        "phash_dist_to_rep": hamming_distance(
                            rep.phash, member.phash
                        ),
                        "dhash_dist_to_rep": hamming_distance(
                            rep.dhash, member.dhash
                        ),
                    }
                )
    return output_path
