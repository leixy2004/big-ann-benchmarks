#!/usr/bin/env python3
from __future__ import annotations

import argparse
import ast
import json
import sys
from pathlib import Path

import h5py
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from benchmark.congestion.compute_gt import gt_dir
from benchmark.congestion.load_runbook import load_runbook_congestion
from benchmark.dataset_io import knn_result_read
from benchmark.datasets import DATASETS


def _parse_value(value):
    if isinstance(value, (list, dict)):
        return value
    if not isinstance(value, str):
        return value
    text = value.strip()
    if not text:
        return []
    for loader in (json.loads, ast.literal_eval):
        try:
            return loader(text)
        except Exception:
            continue
    return value


def _recall_at_k(gt_ids: np.ndarray, run_ids: np.ndarray, k: int) -> float:
    if run_ids.size == 0 or gt_ids.size == 0:
        return 0.0
    k = min(k, gt_ids.shape[1], run_ids.shape[1])
    hits = 0.0
    for g, r in zip(gt_ids[:, :k], run_ids[:, :k]):
        hits += len(set(map(int, g)).intersection(map(int, r))) / float(k)
    return hits / float(len(gt_ids))


def _load_step_groundtruth(ds_name: str, runbook_path: str) -> list[np.ndarray]:
    ds = DATASETS[ds_name]()
    _max_pts, runbook = load_runbook_congestion(ds_name, ds.nb, runbook_path)
    out = []
    base = Path(gt_dir(ds, runbook_path))
    for step_idx, entry in enumerate(runbook[1:], start=1):
        if entry["operation"] == "search":
            ids, _dist = knn_result_read(str(base / f"step{step_idx}.gt100"))
            out.append(ids)
    return out


def _discover_result_sets(results_root: Path) -> list[dict]:
    rows = []
    for algo_dir in sorted(results_root.iterdir()):
        if not algo_dir.is_dir():
            continue
        for csv_path in sorted(algo_dir.glob("*.csv")):
            name = csv_path.name
            if any(tag in name for tag in ["batchLatency", "batchqueryThroughput", "batchinsertThroughtput", "timestamps", "cacheMiss", "batch_recall"]):
                continue
            rows.append({
                "algo": algo_dir.name,
                "csv": csv_path,
                "hdf5": csv_path.with_suffix(".hdf5"),
                "batch_latency": csv_path.with_name(csv_path.stem + "_batchLatency.csv"),
                "batch_query_tp": csv_path.with_name(csv_path.stem + "_batchqueryThroughput.csv"),
                "batch_insert_tp": csv_path.with_name(csv_path.stem + "_batchinsertThroughtput.csv"),
            })
    return rows


def _load_neighbors(h5_path: Path) -> list[np.ndarray]:
    with h5py.File(h5_path, "r") as f:
        keys = sorted(k for k in f.keys() if k.startswith("neighbors_step"))
        return [np.asarray(f[k]) for k in keys]


def build_summary(dataset: str, runbook_path: str, results_root: Path, k: int) -> tuple[pd.DataFrame, dict]:
    step_gt = _load_step_groundtruth(dataset, runbook_path)
    result_sets = _discover_result_sets(results_root)
    rows = []
    aux = {}

    for item in result_sets:
        df = pd.read_csv(item["csv"])
        rec = df.iloc[0].to_dict()
        neighbors = _load_neighbors(item["hdf5"])
        recalls = []
        for gt_ids, run_ids in zip(step_gt, neighbors):
            recalls.append(_recall_at_k(gt_ids, run_ids, k))

        batch_latency = pd.read_csv(item["batch_latency"]) if item["batch_latency"].exists() else pd.DataFrame(columns=["batchLatency"])
        batch_query_tp = pd.read_csv(item["batch_query_tp"]) if item["batch_query_tp"].exists() else pd.DataFrame(columns=["batchThroughput"])
        batch_insert_tp = pd.read_csv(item["batch_insert_tp"]) if item["batch_insert_tp"].exists() else pd.DataFrame(columns=["batchinsertThroughtput"])

        lat_q = _parse_value(rec.get("latencyQuery", []))
        lat_i = _parse_value(rec.get("latencyInsert", []))
        q_tp = _parse_value(rec.get("insertThroughput", []))

        rows.append({
            "algorithm": item["algo"],
            "final_recall": recalls[-1] if recalls else 0.0,
            "mean_query_latency_us": float(np.mean(lat_q)) if isinstance(lat_q, list) and lat_q else np.nan,
            "mean_insert_latency_us": float(np.mean(lat_i)) if isinstance(lat_i, list) and lat_i else np.nan,
            "mean_insert_throughput": float(np.mean(q_tp)) if isinstance(q_tp, list) and q_tp else np.nan,
        })
        aux[item["algo"]] = {
            "step_recalls": recalls,
            "batch_latency": batch_latency["batchLatency"].to_numpy(dtype=float) if not batch_latency.empty else np.array([]),
            "batch_query_tp": batch_query_tp["batchThroughput"].to_numpy(dtype=float) if not batch_query_tp.empty else np.array([]),
            "batch_insert_tp": batch_insert_tp["batchinsertThroughtput"].to_numpy(dtype=float) if not batch_insert_tp.empty else np.array([]),
        }

    return pd.DataFrame(rows), aux


def _save_step_recall(aux: dict, output_dir: Path) -> Path:
    fig, ax = plt.subplots(figsize=(8, 5))
    for algo, payload in aux.items():
        xs = np.arange(1, len(payload["step_recalls"]) + 1)
        ax.plot(xs, payload["step_recalls"], marker="o", linewidth=2, label=algo)
    ax.set_xlabel("Search step")
    ax.set_ylabel("Recall@10")
    ax.set_title("Paper-like Stepwise Recall")
    ax.grid(True, alpha=0.3)
    ax.legend()
    out = output_dir / "paper_like_step_recall.png"
    fig.savefig(out, dpi=220, bbox_inches="tight")
    plt.close(fig)
    return out


def _save_latency_cdf(aux: dict, output_dir: Path) -> Path:
    fig, ax = plt.subplots(figsize=(8, 5))
    for algo, payload in aux.items():
        vals = np.sort(payload["batch_latency"])
        if vals.size == 0:
            continue
        ys = np.linspace(0, 1, vals.size, endpoint=True)
        ax.plot(vals / 1e3, ys, linewidth=2, label=algo)
    ax.set_xlabel("Batch query latency (ms)")
    ax.set_ylabel("CDF")
    ax.set_title("Paper-like Batch Latency CDF")
    ax.grid(True, alpha=0.3)
    ax.legend()
    out = output_dir / "paper_like_batch_latency_cdf.png"
    fig.savefig(out, dpi=220, bbox_inches="tight")
    plt.close(fig)
    return out


def _save_query_tp(aux: dict, output_dir: Path) -> Path:
    fig, ax = plt.subplots(figsize=(8, 5))
    for algo, payload in aux.items():
        vals = payload["batch_query_tp"]
        if vals.size == 0:
            continue
        ax.plot(np.arange(1, len(vals) + 1), vals, marker="o", linewidth=2, label=algo)
    ax.set_xlabel("Continuous query checkpoint")
    ax.set_ylabel("Queries/s")
    ax.set_title("Paper-like Stepwise Query Throughput")
    ax.grid(True, alpha=0.3)
    ax.legend()
    out = output_dir / "paper_like_query_throughput.png"
    fig.savefig(out, dpi=220, bbox_inches="tight")
    plt.close(fig)
    return out


def _save_insert_tp(aux: dict, output_dir: Path) -> Path:
    fig, ax = plt.subplots(figsize=(8, 5))
    for algo, payload in aux.items():
        vals = payload["batch_insert_tp"]
        if vals.size == 0:
            continue
        ax.plot(np.arange(1, len(vals) + 1), vals, marker="o", linewidth=2, label=algo)
    ax.set_xlabel("Insert batch")
    ax.set_ylabel("Vectors/s")
    ax.set_title("Paper-like Insertion Throughput")
    ax.grid(True, alpha=0.3)
    ax.legend()
    out = output_dir / "paper_like_insert_throughput.png"
    fig.savefig(out, dpi=220, bbox_inches="tight")
    plt.close(fig)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate paper-like congestion plots from a specific runbook result set")
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--runbook", required=True)
    parser.add_argument("--results-root", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--k", type=int, default=10)
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    summary, aux = build_summary(args.dataset, args.runbook, Path(args.results_root), args.k)
    summary_path = output_dir / "paper_like_summary.csv"
    summary.sort_values("final_recall", ascending=False).to_csv(summary_path, index=False)
    print(summary_path)
    for path in (
        _save_step_recall(aux, output_dir),
        _save_latency_cdf(aux, output_dir),
        _save_query_tp(aux, output_dir),
        _save_insert_tp(aux, output_dir),
    ):
        print(path)


if __name__ == "__main__":
    main()
