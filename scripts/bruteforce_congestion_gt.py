#!/usr/bin/env python3
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from benchmark.congestion.compute_gt import gt_dir
from benchmark.congestion.load_runbook import load_runbook_congestion
from benchmark.dataset_io import usbin_write
from benchmark.datasets import DATASETS


def _l2_knn(base: np.ndarray, queries: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
    diff = queries[:, None, :] - base[None, :, :]
    dist = np.sum(diff * diff, axis=2, dtype=np.float32)
    order = np.argpartition(dist, kth=min(k - 1, base.shape[0] - 1), axis=1)[:, :k]
    row = np.arange(order.shape[0])[:, None]
    vals = dist[row, order]
    rerank = np.argsort(vals, axis=1)
    order = order[row, rerank]
    vals = vals[row, rerank].astype(np.float32, copy=False)
    return order.astype(np.int32, copy=False), vals


def _write_step_gt(ds, active_ids: list[int], step: int, runbook_path: str, k: int) -> None:
    base = ds.get_data_in_range(0, ds.nb)[np.asarray(active_ids, dtype=np.int32)]
    queries = ds.get_queries()
    ids, dist = _l2_knn(base, queries, min(k, base.shape[0]))
    remapped = np.asarray(active_ids, dtype=np.int32)[ids]
    out_dir = Path(gt_dir(ds, runbook_path))
    out_dir.mkdir(parents=True, exist_ok=True)
    usbin_write(remapped, dist, str(out_dir / f"step{step}.gt100"))


def _write_batch_gt(ds, active_ids: list[int], batch_op_idx: int, batch_idx: int, runbook_path: str, k: int) -> None:
    base = ds.get_data_in_range(0, ds.nb)[np.asarray(active_ids, dtype=np.int32)]
    queries = ds.get_queries()
    ids, dist = _l2_knn(base, queries, min(k, base.shape[0]))
    remapped = np.asarray(active_ids, dtype=np.int32)[ids]
    out_dir = Path(gt_dir(ds, runbook_path))
    out_dir.mkdir(parents=True, exist_ok=True)
    usbin_write(remapped, dist, str(out_dir / f"batch{batch_op_idx}_{batch_idx}.gt100"))


def generate(runbook_path: str, dataset_name: str, k: int = 100) -> None:
    ds = DATASETS[dataset_name]()
    _max_pts, runbook = load_runbook_congestion(dataset_name, ds.nb, runbook_path)

    active: dict[int, int] = {}
    batch_op_idx = 0
    search_step = 1

    for entry in runbook[1:]:
        op = entry["operation"]
        if op in {"initial", "insert", "batch_insert"}:
            for idx in range(entry["start"], entry["end"]):
                active[idx] = idx
        elif op == "delete":
            for idx in range(entry["start"], entry["end"]):
                active.pop(idx, None)
        elif op == "batch_insert_delete":
            for idx in range(entry["start"], entry["end"]):
                active[idx] = idx
            deletion_percentage = float(entry["deletion_percentage"])
            batch_size = int(entry["batchSize"])
            delete_start = int(entry["end"] - batch_size * deletion_percentage)
            for idx in range(delete_start, entry["end"]):
                active.pop(idx, None)

        if op == "batch_insert":
            start = int(entry["start"])
            end = int(entry["end"])
            batch_size = int(entry["batchSize"])
            total = end - start
            threshold = max(total / 100.0, 1.0)
            counter = 0
            batch_idx = 0
            for offset in range(0, total, batch_size):
                span = min(batch_size, total - offset)
                counter += span
                if counter >= threshold:
                    _write_batch_gt(ds, sorted(active.keys()), batch_op_idx, batch_idx, runbook_path, k)
                    counter = 0
                batch_idx += 1
            batch_op_idx += 1

        if op == "search":
            _write_step_gt(ds, sorted(active.keys()), search_step, runbook_path, k)
        search_step += 1


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate congestion ground truth by brute force for small datasets")
    parser.add_argument("--runbook", required=True)
    parser.add_argument("--dataset", required=True, choices=DATASETS.keys())
    parser.add_argument("--k", type=int, default=100)
    args = parser.parse_args()
    generate(args.runbook, args.dataset, args.k)


if __name__ == "__main__":
    main()
