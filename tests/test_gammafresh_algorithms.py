from __future__ import annotations

import importlib
from pathlib import Path

import numpy as np

from benchmark.algorithms.definitions import get_definitions


_ROOT = Path(__file__).resolve().parents[1]
_CONFIG = _ROOT / "neurips23" / "congestion" / "gammafresh" / "config.yaml"


class _FakeIndex:
    def __init__(self, *_args, **_kwargs):
        self._size = 0
        self.last_queries = None
        self.initial_loaded = False

    def add(self, ids, vectors):
        self._size += len(ids)
        self.last_vectors = vectors

    def initial_load(self, ids, vectors):
        self.initial_loaded = True
        self.add(ids, vectors)

    def delete(self, ids):
        self._size -= len(ids)
        return len(ids)

    def search(self, query, k):
        self.last_queries = query
        rows = query.shape[0]
        return np.zeros((rows, k), dtype=np.uint64), np.zeros((rows, k), dtype=np.float32)

    def size(self):
        return self._size


def test_streaming_gammafresh_adapter(monkeypatch):
    module = importlib.import_module("neurips23.streaming.gammafresh.gammafresh")
    monkeypatch.setattr(module, "Index", _FakeIndex)

    algo = module.gammafresh("euclidean", {"backend": "HNSW", "gamma_fresh": {}, "backend_config": {}})
    algo.setup("float32", 128, 4)

    ids = np.arange(3, dtype=np.uint64)
    vecs = np.ones((3, 4), dtype=np.float32)
    algo.insert(vecs, ids)
    algo.query(vecs[:1], 2)
    algo.delete(ids[:1])

    assert algo.res.shape == (1, 2)


def test_congestion_gammafresh_adapter(monkeypatch):
    streaming_module = importlib.import_module("neurips23.streaming.gammafresh.gammafresh")
    monkeypatch.setattr(streaming_module, "Index", _FakeIndex)
    module = importlib.import_module("neurips23.congestion.gammafresh.gammafresh")

    algo = module.gammafresh("euclidean", {"backend": "HNSW", "gamma_fresh": {}, "backend_config": {}})
    algo.setup("float32", 64, 4)
    algo.initial_load(np.ones((2, 4), dtype=np.float32), np.arange(2, dtype=np.uint64))
    algo.query(np.ones((1, 4), dtype=np.float32), 1)

    assert algo.res.shape == (1, 1)
    assert algo.workers[0].my_index_algo.index.initial_loaded is True


def test_congestion_gammafresh_definitions_cover_paper_datasets():
    definitions = get_definitions(
        str(_CONFIG),
        128,
        "sift",
        "euclidean",
        10,
    )
    assert definitions
    assert all(defn.algorithm == "gammafresh" for defn in definitions)

    openimage = get_definitions(
        str(_CONFIG),
        512,
        "openimage-streaming",
        "euclidean",
        10,
    )
    assert openimage

    multimodal = get_definitions(
        str(_CONFIG),
        768,
        "coco",
        "euclidean",
        10,
    )
    assert multimodal
