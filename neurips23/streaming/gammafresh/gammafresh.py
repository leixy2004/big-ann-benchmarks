from __future__ import annotations

import copy
import sys
from pathlib import Path
from typing import Any

import numpy as np

from neurips23.streaming.base import BaseStreamingANN


_ROOT = Path(__file__).resolve().parents[4]
_GAMMAFRESH_ROOT = _ROOT / "GammaFresh"
_GAMMAFRESH_BINDINGS = _GAMMAFRESH_ROOT / "build" / "src" / "bindings" / "python"
_GAMMAFRESH_PYTHON = _GAMMAFRESH_ROOT / "python"
for _path in (_GAMMAFRESH_BINDINGS, _GAMMAFRESH_PYTHON):
    path_str = str(_path)
    if _path.exists() and path_str not in sys.path:
        sys.path.insert(0, path_str)

from candy import Index  # type: ignore  # noqa: E402


DEFAULT_HNSW = {
    "m": 32,
    "ef_construction": 100,
    "ef_search": 100,
    "tombstone_rebuild_threshold": 512,
}

DEFAULT_FRESH_VAMANA = {
    "alpha": 1.1,
    "L": 60,
    "R": 18,
    "batch_size": 1500,
    "max_iterations": 100,
    "num_lock_shards": 64,
}

DEFAULT_GAMMA_FRESH = {
    "backend": "HNSW",
    "log_interval": 0,
    "split_factor": 4.0,
    "gamma_split_threshold": 0.5,
    "maintenance_interval": 64,
    "maintenance_query_interval": 64,
    "maintenance_query_threshold_scale": 0.5,
    "min_size_for_split": 32,
    "candidate_reserve_size": 64,
    "ema_beta": 0.05,
    "radius_beta": 0.1,
    "bic_min_variance": 1e-6,
    "bic_gaussian_log_coeff": -0.5,
    "bic_log_likelihood_weight": 1.0,
    "bic_min_improvement": 2.0,
    "bic_min_points": 4,
    "slab_size": 2097152,
    "internal_logs_dir": str(_ROOT / "results" / "gammafresh" / "internal_logs"),
    "placement_controller": {
        "ema_beta": 0.05,
        "newcomer_epsilon_ms": 0.0,
        "migration_epsilon_ms": 0.0,
        "default_expected_lifetime_ops": 1000.0,
    },
}


def _deep_update(base: dict[str, Any], updates: dict[str, Any]) -> dict[str, Any]:
    for key, value in updates.items():
        if isinstance(value, dict) and isinstance(base.get(key), dict):
            _deep_update(base[key], value)
        else:
            base[key] = value
    return base


def _build_config(
    *,
    dim: int,
    backend: str,
    gammafresh: dict[str, Any] | None,
    backend_config: dict[str, Any] | None,
) -> dict[str, Any]:
    payload = {
        "global": {"dim": int(dim)},
        "indexes": {
            "gamma_fresh": copy.deepcopy(DEFAULT_GAMMA_FRESH),
            "hnsw": copy.deepcopy(DEFAULT_HNSW),
            "fresh_vamana": copy.deepcopy(DEFAULT_FRESH_VAMANA),
        },
    }
    payload["indexes"]["gamma_fresh"]["backend"] = backend
    if gammafresh:
        _deep_update(payload["indexes"]["gamma_fresh"], gammafresh)
    if backend == "HNSW" and backend_config:
        _deep_update(payload["indexes"]["hnsw"], backend_config)
    if backend == "FreshVamana" and backend_config:
        _deep_update(payload["indexes"]["fresh_vamana"], backend_config)
    return payload


class gammafresh(BaseStreamingANN):
    def __init__(self, metric, index_params):
        if metric not in {"euclidean", "angular"}:
            raise ValueError(f"GammaFresh streaming adapter only supports euclidean/angular, got {metric}")
        self.metric = metric
        self.index_params = index_params or {}
        self.name = "gammafresh"
        self.index = None
        self._query_args: dict[str, Any] = {}

    def setup(self, dtype, max_pts, ndim):
        if str(dtype) != "float32":
            raise ValueError(f"GammaFresh only supports float32 vectors, got {dtype}")
        backend = self.index_params.get("backend", "HNSW")
        gammafresh_cfg = dict(self.index_params.get("gamma_fresh", {}))
        gammafresh_cfg.setdefault("internal_logs_dir", "results/gammafresh/internal_logs")
        backend_cfg = dict(self.index_params.get("backend_config", {}))
        payload = _build_config(
            dim=int(ndim),
            backend=backend,
            gammafresh=gammafresh_cfg,
            backend_config=backend_cfg,
        )
        self.index = Index("GammaFresh", int(ndim), config=payload)

    def insert(self, X, ids):
        assert self.index is not None
        vectors = np.ascontiguousarray(X, dtype=np.float32)
        vector_ids = np.ascontiguousarray(ids, dtype=np.uint64)
        self.index.add(vector_ids, vectors)

    def initial_load(self, X, ids):
        assert self.index is not None
        vectors = np.ascontiguousarray(X, dtype=np.float32)
        vector_ids = np.ascontiguousarray(ids, dtype=np.uint64)
        self.index.initial_load(vector_ids, vectors)

    def delete(self, ids):
        assert self.index is not None
        vector_ids = np.ascontiguousarray(ids, dtype=np.uint64)
        self.index.delete(vector_ids)

    def query(self, X, k):
        assert self.index is not None
        queries = np.ascontiguousarray(X, dtype=np.float32)
        res_ids, _ = self.index.search(queries, k)
        self.res = res_ids.astype(np.uint32, copy=False)

    def set_query_arguments(self, query_args):
        self._query_args = query_args or {}

    def get_memory_usage(self):
        if self.index is None:
            return 0
        return super().get_memory_usage()
