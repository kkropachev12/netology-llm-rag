from tempfile import TemporaryDirectory

import numpy as np
import pytest

from docdb_rag.vector_bench import (
    ChromaStore, QdrantStore, Query, exact_top5, generate_dataset,
    search_queries, stress_test, jaccard,
)


def test_dataset_reproducible():
    records = generate_dataset(600)
    assert records == generate_dataset(600)
    assert len({record.id for record in records}) == 600
    assert {record.metadata["lang"] for record in records} == {"ru", "en"}
    assert all(set(record.metadata) == {"category", "lang", "year", "priority"} for record in records)
    assert len(search_queries()) == 15
    assert sum(bool(q.filters) for q in search_queries()) == 5


@pytest.mark.parametrize("store_type", [QdrantStore, ChromaStore])
def test_search_exact_and_filters(store_type):
    records = generate_dataset(60)
    rng = np.random.default_rng(10)
    vectors = rng.normal(size=(60, 384)).astype(np.float32)
    vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)
    filters = {key: records[0].metadata[key] for key in ("lang", "category")}
    with TemporaryDirectory() as path:
        store = store_type(path, "test_collection", 384)
        try:
            store.insert(records, vectors)
            for conditions in ({}, filters, {"year": 1900}):
                actual = store.search(vectors[0], conditions)
                exact = exact_top5(records, vectors, vectors[0], conditions)
                assert actual == exact
            stress = stress_test(store, [Query("test", filters)], vectors[:1])
            assert stress["parallel_wall_ms"] > 0
            assert stress["sequential_wall_ms"] > 0
        finally:
            store.close()


def test_overlap():
    assert jaccard([1, 2, 3], [2, 3, 4]) == .5
    assert jaccard([], []) == 1
