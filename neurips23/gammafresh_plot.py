from __future__ import annotations

import ast
import argparse
import json
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import pandas as pd


def _parse_metrics(value: Any) -> list[dict[str, Any]]:
    if value is None:
        return []
    if isinstance(value, list):
        return value
    if isinstance(value, str):
        text = value.strip()
        if not text:
            return []
        for loader in (json.loads, ast.literal_eval):
            try:
                parsed = loader(text)
                if isinstance(parsed, list):
                    return parsed
            except Exception:
                continue
    return []


def collect_gamma_sweep_rows(results_root: str | Path) -> pd.DataFrame:
    root = Path(results_root)
    rows: list[dict[str, Any]] = []
    for csv_path in sorted(root.rglob("*.csv")):
        if csv_path.name.endswith(("_batchLatency.csv", "_batchqueryThroughput.csv", "_batchinsertThroughtput.csv")):
            continue
        try:
            df = pd.read_csv(csv_path)
        except Exception:
            continue
        if df.empty or "gamma_sweep_metrics" not in df.columns:
            continue
        record = df.iloc[0].to_dict()
        for metric in _parse_metrics(record.get("gamma_sweep_metrics")):
            insert_count = int(metric.get("insert_count", 0))
            delete_count = int(metric.get("delete_count", 0))
            query_count = int(metric.get("query_count", 0))
            total_time = float(metric.get("total_time_sec", 0.0) or 0.0)
            total_ops = int(metric.get("total_ops", insert_count + delete_count + query_count))
            write_ops = insert_count + delete_count
            rows.append(
                {
                    "source_csv": str(csv_path),
                    "gamma": float(metric.get("gamma", 0.0)),
                    "total_ops": total_ops,
                    "total_time_sec": total_time,
                    "ops_per_sec": (total_ops / total_time) if total_time > 0 else 0.0,
                    "insert_count": insert_count,
                    "delete_count": delete_count,
                    "query_count": query_count,
                    "write_count": write_ops,
                    "observed_gamma": (query_count / write_ops) if write_ops > 0 else float("inf"),
                    "mean_insert_latency_us": _mean(metric.get("insert_latencies")),
                    "mean_delete_latency_us": _mean(metric.get("delete_latencies")),
                    "mean_query_latency_us": _mean(metric.get("query_latencies")),
                }
            )
    frame = pd.DataFrame(rows)
    if not frame.empty:
        frame = frame.sort_values("gamma").reset_index(drop=True)
    return frame


def _mean(values: Any) -> float:
    if values is None:
        return 0.0
    if isinstance(values, str):
        try:
            values = json.loads(values)
        except Exception:
            try:
                values = ast.literal_eval(values)
            except Exception:
                return 0.0
    if not values:
        return 0.0
    return float(sum(values) / len(values))


def plot_gamma_sweep(results_root: str | Path, output_dir: str | Path) -> list[str]:
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    frame = collect_gamma_sweep_rows(results_root)
    if frame.empty:
        raise FileNotFoundError(f"No gamma_sweep_metrics CSV rows found under {results_root}")

    exported = [str(output / "gamma_sweep_metrics.csv")]
    frame.to_csv(exported[0], index=False)

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(frame["gamma"], frame["ops_per_sec"], marker="o", linewidth=2.5, color="#136f63")
    ax.set_xscale("log")
    ax.set_xlabel("Workload gamma")
    ax.set_ylabel("Throughput (ops/s)")
    ax.set_title("GammaFresh Congestion Throughput")
    ax.grid(True, alpha=0.3)
    throughput_path = output / "gammafresh_congestion_throughput.png"
    fig.savefig(throughput_path, dpi=220, bbox_inches="tight")
    plt.close(fig)
    exported.append(str(throughput_path))

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(frame["gamma"], frame["mean_query_latency_us"], marker="o", linewidth=2.5, color="#b04a2f")
    ax.set_xscale("log")
    ax.set_xlabel("Workload gamma")
    ax.set_ylabel("Mean query latency (us)")
    ax.set_title("GammaFresh Congestion Query Latency")
    ax.grid(True, alpha=0.3)
    latency_path = output / "gammafresh_congestion_query_latency.png"
    fig.savefig(latency_path, dpi=220, bbox_inches="tight")
    plt.close(fig)
    exported.append(str(latency_path))

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(frame["gamma"], frame["observed_gamma"], marker="o", linewidth=2.5, color="#355070")
    ax.plot(frame["gamma"], frame["gamma"], linestyle="--", color="#6d597a", alpha=0.7, label="target gamma")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Target workload gamma")
    ax.set_ylabel("Observed Q / (I + D)")
    ax.set_title("GammaFresh Congestion Gamma Realization")
    ax.grid(True, alpha=0.3)
    ax.legend()
    gamma_path = output / "gammafresh_congestion_observed_gamma.png"
    fig.savefig(gamma_path, dpi=220, bbox_inches="tight")
    plt.close(fig)
    exported.append(str(gamma_path))

    return exported


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot GammaFresh congestion gamma-sweep results")
    parser.add_argument("--results-root", required=True, help="Root directory containing gamma-sweep result CSVs")
    parser.add_argument("--output-dir", required=True, help="Directory for generated figures")
    args = parser.parse_args()

    for path in plot_gamma_sweep(args.results_root, args.output_dir):
        print(path)


if __name__ == "__main__":
    main()
