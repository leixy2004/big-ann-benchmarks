from __future__ import annotations

from pathlib import Path

import pandas as pd

from neurips23.gammafresh_plot import plot_gamma_sweep


def test_gammafresh_plotting(tmp_path: Path):
    results_root = tmp_path / "results"
    output_dir = tmp_path / "figures"
    csv_dir = results_root / "run_a"
    csv_dir.mkdir(parents=True)
    results = csv_dir / "gamma.csv"
    pd.DataFrame(
        [
            {
                "gamma_sweep_metrics": str(
                    [
                        {
                            "gamma": 1.0,
                            "total_ops": 100,
                            "insert_count": 25,
                            "delete_count": 25,
                            "query_count": 50,
                            "total_time_sec": 10.0,
                            "insert_latencies": [100.0, 120.0],
                            "delete_latencies": [90.0, 110.0],
                            "query_latencies": [80.0, 85.0],
                        }
                    ]
                )
            }
        ]
    ).to_csv(results, index=False)

    generated = plot_gamma_sweep(results_root, output_dir)
    assert generated
    for path in generated:
        assert Path(path).exists()
