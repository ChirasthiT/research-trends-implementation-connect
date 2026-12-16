"""Configuration-grouped partitions and alignment to an existing ANN experiment."""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
import torch


def random_parts(indices, groups, seed):
    by_group = {}
    for idx in indices:
        by_group.setdefault(groups[idx], []).append(int(idx))
    keys = list(by_group)
    n = len(keys)
    if n < 3:
        raise ValueError("At least three distinct configurations are required.")
    perm = torch.randperm(n, generator=torch.Generator().manual_seed(seed)).tolist()
    nv = max(1, int(0.15 * n))
    nt = min(n - nv - 1, max(1, int(0.70 * n)))

    def expand(order):
        return np.asarray([idx for pos in order for idx in by_group[keys[pos]]], dtype=np.int64)

    return {
        "train": expand(perm[:nt]),
        "val": expand(perm[nt : nt + nv]),
        "test": expand(perm[nt + nv :]),
    }


def from_manifest(path, data, seed):
    ids = {str(n): i for i, n in enumerate(data["ids"])}
    hashes = {h.decode(): i for i, h in enumerate(data["hashes"])}
    parts = {k: [] for k in ("train", "val", "test")}
    seen = set()
    with Path(path).open(encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        names = set(reader.fieldnames or [])
        if "split" not in names or not names.intersection({"id_implementation", "hash_configuration"}):
            raise ValueError("Split CSV needs split and id_implementation or hash_configuration.")
        for line, row in enumerate(reader, 2):
            tag = row["split"].strip().lower()
            tag = "val" if tag in {"valid", "validation"} else tag
            if tag not in parts:
                raise ValueError(f"Line {line}: unknown split {tag!r}")
            keys = []
            if row.get("id_implementation", "").strip():
                keys.append(ids.get(row["id_implementation"].strip()))
            if row.get("hash_configuration", "").strip():
                keys.append(hashes.get(row["hash_configuration"].strip().lower()))
            if not keys or None in keys or len(set(keys)) != 1:
                raise ValueError(f"Line {line}: ID/hash is unknown, ineligible or inconsistent.")
            idx = keys[0]
            if idx in seen:
                raise ValueError(f"Line {line}: repeated implementation.")
            seen.add(idx)
            parts[tag].append(idx)
    if not parts["train"] or not parts["test"]:
        raise ValueError("Supply at least one train row and one test row.")
    if not parts["val"]:
        # For a two-way ANN split, preserve its entire test set.
        train = parts["train"]
        groups = list(dict.fromkeys(data["groups"][i] for i in train))
        if len(groups) < 2:
            raise ValueError("Need at least two train groups to reserve validation data.")
        perm = torch.randperm(len(groups), generator=torch.Generator().manual_seed(seed)).tolist()
        val = {groups[i] for i in perm[: max(1, int(0.15 * len(groups)))]}
        parts["val"] = [i for i in train if data["groups"][i] in val]
        parts["train"] = [i for i in train if data["groups"][i] not in val]
        print(
            "Reserved 15% of supplied training groups for validation. The supplied test rows are preserved.",
            flush=True,
        )
    return {k: np.asarray(v, dtype=np.int64) for k, v in parts.items()}


def extend_parts(parts, data, extra, seed):
    """Add rows ``extra`` (failed designs) to partitions of the successful rows.

    A row whose configuration group already has a partition joins it, so an
    equivalent design never straddles train and test. Remaining groups are split
    70/15/15 with the same seed. Existing assignments do not change, so a
    regression run's test rows stay inside the classification test set.
    """
    groups = data["groups"]
    owner = {g: tag for tag in ("train", "val", "test") for g in groups[parts[tag]]}
    out = {k: list(v) for k, v in parts.items()}
    fresh = {}
    for i in extra:
        tag = owner.get(groups[i])
        if tag is None:
            fresh.setdefault(groups[i], []).append(int(i))
        else:
            out[tag].append(int(i))
    keys = list(fresh)
    perm = torch.randperm(len(keys), generator=torch.Generator().manual_seed(seed)).tolist()
    nt, nv = int(0.70 * len(keys)), int(0.15 * len(keys))
    for pos, k in enumerate(perm):
        tag = "train" if pos < nt else "val" if pos < nt + nv else "test"
        out[tag].extend(fresh[keys[k]])
    # Training reads rows in stored order (as upstream, without per-epoch
    # shuffling), so interleave failed rows once instead of appending them.
    g = torch.Generator().manual_seed(seed)
    return {
        k: np.asarray(v, dtype=np.int64)[torch.randperm(len(v), generator=g).numpy()]
        for k, v in out.items()
    }


def overlap_counts(parts, groups):
    train, val, test = (set(groups[parts[tag]]) for tag in ("train", "val", "test"))
    return {
        "train_val_groups": len(train & val),
        "train_test_groups": len(train & test),
        "val_test_groups": len(val & test),
        "test_rows_with_equivalent_training_design": sum(g in train for g in groups[parts["test"]]),
    }


def write_splits(path, parts, data, templates):
    with Path(path).open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "id_implementation",
                "hash_configuration",
                "split",
                "id_configuration_space",
                "top_module",
                "configuration_group",
            ]
        )
        for split, rows in parts.items():
            for i in rows:
                sid = int(data["spaces"][i])
                writer.writerow(
                    [
                        data["ids"][i],
                        data["hashes"][i].decode(),
                        split,
                        sid,
                        templates[sid]["top"],
                        data["groups"][i].decode(),
                    ]
                )
