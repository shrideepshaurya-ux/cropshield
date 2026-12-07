"""Perceptual hashing (pHash) and fast near-duplicate detection utilities."""

from __future__ import annotations

from collections import defaultdict
from typing import Any

import numpy as np
from PIL import Image
from scipy.fft import dct

try:
    import imagehash as _imagehash
except ImportError:  # pragma: no cover - tested via fallback when ImageHash is absent
    _imagehash = None


_POPCOUNT_LUT = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)


def _bool_matrix_to_uint64(bits: np.ndarray) -> int:
    """Pack an 8x8 (or <=64 bit) boolean array into a big-endian unsigned integer."""
    flat = np.asarray(bits, dtype=np.uint8).ravel()
    if flat.size > 64:
        raise ValueError(f"Expected at most 64 hash bits, got {flat.size}")
    value = 0
    for bit in flat:
        value = (value << 1) | int(bit)
    return value


def compute_phash_uint64(
    image: Image.Image,
    hash_size: int = 8,
    highfreq_factor: int = 4,
) -> int:
    """Compute a 64-bit perceptual hash (pHash) matching ImageHash's algorithm.

    Uses ``imagehash.phash`` when installed, and falls back to an identical
    Pillow LANCZOS + SciPy 2D-DCT median threshold computation otherwise.
    """
    if hash_size * hash_size > 64:
        raise ValueError("hash_size * hash_size must be <= 64 for uint64 packing.")

    if _imagehash is not None:
        h = _imagehash.phash(
            image,
            hash_size=hash_size,
            highfreq_factor=highfreq_factor,
        )
        return _bool_matrix_to_uint64(h.hash)

    img_size = hash_size * highfreq_factor
    gray = image.convert("L").resize((img_size, img_size), Image.Resampling.LANCZOS)
    pixels = np.asarray(gray, dtype=np.float64)
    dct_rows = dct(pixels, axis=0)
    dct_2d = dct(dct_rows, axis=1)
    dct_lowfreq = dct_2d[:hash_size, :hash_size]
    median_val = float(np.median(dct_lowfreq))
    diff = dct_lowfreq > median_val
    return _bool_matrix_to_uint64(diff)


def uint64_to_hex(hash_int: int, num_hex_chars: int = 16) -> str:
    """Format a 64-bit integer perceptual hash as a fixed-width hex string."""
    return f"{int(hash_int):0{num_hex_chars}x}"


def hamming_distance_uint64(a: int, b: int) -> int:
    """Exact Hamming distance between two 64-bit integer hashes."""
    return int(a ^ b).bit_count()


def _band_specs(num_bands: int) -> list[tuple[int, int]]:
    """Partition 64 bits into num_bands disjoint (shift, mask) slices."""
    base_width, extra = divmod(64, num_bands)
    specs: list[tuple[int, int]] = []
    shift = 0
    for i in range(num_bands):
        width = base_width + (1 if i < extra else 0)
        mask = (1 << width) - 1
        specs.append((shift, mask))
        shift += width
    return specs


def _find_pairs_pigeonhole(
    records: list[dict[str, Any]],
    max_hamming_distance: int,
) -> list[dict[str, Any]]:
    """Exact multi-index hashing using max_hamming_distance + 1 disjoint bands."""
    num_bands = max_hamming_distance + 1
    specs = _band_specs(num_bands)
    hashes = [int(r["phash_uint64"]) for r in records]
    candidate_pairs: set[tuple[int, int]] = set()

    for shift, mask in specs:
        buckets: dict[int, list[int]] = defaultdict(list)
        for idx, h in enumerate(hashes):
            buckets[(h >> shift) & mask].append(idx)
        for bucket in buckets.values():
            if len(bucket) < 2:
                continue
            for pos_a in range(len(bucket) - 1):
                ia = bucket[pos_a]
                ha = hashes[ia]
                for pos_b in range(pos_a + 1, len(bucket)):
                    ib = bucket[pos_b]
                    if (ha ^ hashes[ib]).bit_count() <= max_hamming_distance:
                        pair = (ia, ib) if ia < ib else (ib, ia)
                        candidate_pairs.add(pair)

    pairs: list[dict[str, Any]] = []
    for idx_a, idx_b in sorted(candidate_pairs):
        rec_a = records[idx_a]
        rec_b = records[idx_b]
        dist = (hashes[idx_a] ^ hashes[idx_b]).bit_count()
        pairs.append(
            {
                "path_a": rec_a["relative_path"],
                "class_a": rec_a["class_name"],
                "phash_a": uint64_to_hex(hashes[idx_a]),
                "path_b": rec_b["relative_path"],
                "class_b": rec_b["class_name"],
                "phash_b": uint64_to_hex(hashes[idx_b]),
                "hamming_distance": dist,
                "same_class": rec_a["class_name"] == rec_b["class_name"],
            }
        )
    return pairs


def find_near_duplicate_pairs(
    records: list[dict[str, Any]],
    max_hamming_distance: int = 4,
    block_size: int = 256,
) -> list[dict[str, Any]]:
    """Find all pairs of records whose pHash Hamming distance <= max_hamming_distance.

    Uses exact pigeonhole multi-index bucketing for small thresholds (<= 6) and
    blocked NumPy uint64 XOR popcount otherwise.
    """
    n = len(records)
    if n < 2:
        return []
    if max_hamming_distance < 0 or max_hamming_distance > 64:
        raise ValueError("max_hamming_distance must be between 0 and 64.")

    if max_hamming_distance <= 6 and n >= 64:
        return _find_pairs_pigeonhole(records, max_hamming_distance)

    hashes = np.array([int(r["phash_uint64"]) for r in records], dtype=np.uint64)
    pairs: list[dict[str, Any]] = []

    for start in range(0, n - 1, block_size):
        end = min(start + block_size, n - 1)
        block_hashes = hashes[start:end, None]  # (B, 1)
        target_hashes = hashes[start + 1 :]  # (M,)
        xor_matrix = block_hashes ^ target_hashes[None, :]  # (B, M)
        xor_bytes = xor_matrix.view(np.uint8).reshape(end - start, len(target_hashes), 8)
        distances = _POPCOUNT_LUT[xor_bytes].sum(axis=2, dtype=np.uint8)

        # Keep only strictly upper-triangular pairs: (start + bi) < (start + 1 + tj)
        local_rows, local_cols = np.where(distances <= max_hamming_distance)
        for bi, tj in zip(local_rows.tolist(), local_cols.tolist()):
            idx_a = start + bi
            idx_b = start + 1 + tj
            if idx_b <= idx_a:
                continue
            rec_a = records[idx_a]
            rec_b = records[idx_b]
            pairs.append(
                {
                    "path_a": rec_a["relative_path"],
                    "class_a": rec_a["class_name"],
                    "phash_a": uint64_to_hex(rec_a["phash_uint64"]),
                    "path_b": rec_b["relative_path"],
                    "class_b": rec_b["class_name"],
                    "phash_b": uint64_to_hex(rec_b["phash_uint64"]),
                    "hamming_distance": int(distances[bi, tj]),
                    "same_class": rec_a["class_name"] == rec_b["class_name"],
                }
            )

    return pairs


def summarize_duplicate_clusters(
    pairs: list[dict[str, Any]],
) -> dict[str, Any]:
    """Group duplicate pairs into connected components and compute summary counts."""
    if not pairs:
        return {
            "total_pairs": 0,
            "exact_pairs": 0,
            "near_pairs": 0,
            "within_class_pairs": 0,
            "cross_class_pairs": 0,
            "num_clusters": 0,
            "images_in_clusters": 0,
            "redundant_images_estimate": 0,
            "clusters": [],
        }

    parent: dict[str, str] = {}

    def find(x: str) -> str:
        while parent.get(x, x) != x:
            parent[x] = parent.get(parent[x], parent[x])
            x = parent[x]
        return parent.setdefault(x, x)

    def union(a: str, b: str) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    path_to_class: dict[str, str] = {}
    exact_pairs = 0
    within_class_pairs = 0
    cross_class_pairs = 0

    for p in pairs:
        pa, pb = p["path_a"], p["path_b"]
        path_to_class[pa] = p["class_a"]
        path_to_class[pb] = p["class_b"]
        union(pa, pb)
        if p["hamming_distance"] == 0:
            exact_pairs += 1
        if p["same_class"]:
            within_class_pairs += 1
        else:
            cross_class_pairs += 1

    grouped: dict[str, list[str]] = defaultdict(list)
    for path in sorted(path_to_class):
        grouped[find(path)].append(path)

    clusters = []
    for cid, members in enumerate(sorted(grouped.values(), key=lambda m: (-len(m), m[0]))):
        classes = sorted({path_to_class[m] for m in members})
        clusters.append(
            {
                "cluster_id": cid,
                "size": len(members),
                "classes": classes,
                "cross_class": len(classes) > 1,
                "members": members,
            }
        )

    images_in_clusters = sum(c["size"] for c in clusters)
    return {
        "total_pairs": len(pairs),
        "exact_pairs": exact_pairs,
        "near_pairs": len(pairs) - exact_pairs,
        "within_class_pairs": within_class_pairs,
        "cross_class_pairs": cross_class_pairs,
        "num_clusters": len(clusters),
        "images_in_clusters": images_in_clusters,
        "redundant_images_estimate": images_in_clusters - len(clusters),
        "clusters": clusters,
    }
