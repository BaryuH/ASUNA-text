import csv
import hashlib
import json

import numpy as np
import pytest

import backend.search as search
from backend.prepare_queries import prepare_queries
from backend.search import CAPTION_MODEL, PreparationError, SearchIndex, build_image_index


class Encoder:
    calls = []

    def __init__(self, method, download=False):
        self.method = method
        self.calls.append((method, download))

    def encode_text(self, texts):
        return np.array([[1, 2] if "blue" in text else [2, 1] for text in texts], dtype=np.float32)

    def encode_images(self, paths):
        return np.array([[1, 0], [0, 1]], dtype=np.float32)


@pytest.fixture
def corpus(tmp_path, monkeypatch):
    image_dir = tmp_path / "images"
    image_dir.mkdir()
    docs = []
    captions = tmp_path / "captions.csv"
    with captions.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=["image_id", "caption", "model", "image_sha256"])
        writer.writeheader()
        for image_id, text in (("A", "red person"), ("B", "blue person")):
            data = image_id.encode()
            (image_dir / f"{image_id}.jpg").write_bytes(data)
            docs.append({"image_id": image_id, "pose_name": "pose", "channel": "channel",
                         "video_url": "url", "timestamp": "1"})
            writer.writerow({"image_id": image_id, "caption": text, "model": CAPTION_MODEL,
                             "image_sha256": hashlib.sha256(data).hexdigest()})
    query_path = tmp_path / "queries.csv"
    with query_path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=["query_id", "query"])
        writer.writeheader()
        writer.writerows({"query_id": f"Q{i:02}", "query": f"query {i} blue"} for i in range(1, 11))
    monkeypatch.setattr(search, "QUERY_PATH", query_path)
    index = SearchIndex(docs, image_dir, captions, tmp_path / "indexes", Encoder)
    Encoder.calls.clear()
    return index


@pytest.mark.parametrize("method", ["pe-core", "siglip2", "bge-m3", "fusion", "bm25"])
def test_indexed_ranking_matches_free_text_without_serving_encoder(corpus, method):
    backbone = "bge-m3" if method in ("fusion", "bge-m3") else method
    if backbone != "bm25":
        prepare_queries(corpus.documents, corpus.image_dir, corpus.captions_path, corpus.index_dir, backbone, Encoder)
    if backbone in ("pe-core", "siglip2"):
        build_image_index(corpus.documents, corpus.image_dir, corpus.index_dir, backbone, Encoder)
    query = search.canonical_queries()[0]
    expected = corpus.search(query, 2, method)
    corpus.encoder = None
    corpus.active_method = None
    Encoder.calls.clear()
    actual = corpus.search_indexed(query, 2, method)
    assert [row["image_id"] for row in actual] == [row["image_id"] for row in expected]
    for actual_row, expected_row in zip(actual, expected):
        for field in ("semantic_score", "bm25_score", "rrf_score"):
            if expected_row[field] is None:
                assert actual_row[field] is None
            else:
                assert actual_row[field] == pytest.approx(expected_row[field])
    assert corpus.search_indexed(query, 2, method) == actual
    assert not Encoder.calls
    if backbone != "bm25":
        vectors, captions = corpus._prepared_cache[backbone][1]
        assert not vectors.flags.writeable
        assert captions is None or not captions.flags.writeable


def test_missing_and_stale_artifacts_are_actionable(corpus):
    query = search.canonical_queries()[0]
    with pytest.raises(PreparationError, match="prepare_queries --method bge-m3"):
        corpus.search_indexed(query, 2, "fusion")
    prepare_queries(corpus.documents, corpus.image_dir, corpus.captions_path, corpus.index_dir, "bge-m3", Encoder)
    corpus.search_indexed(query, 2, "fusion")
    corpus.captions_path.write_text(corpus.captions_path.read_text(encoding="utf-8").replace("red person", "green person"), encoding="utf-8")
    with pytest.raises(PreparationError, match="stale.*prepare_queries --method bge-m3"):
        corpus.search_indexed(query, 2, "fusion")


@pytest.mark.parametrize("damage", ["model", "query", "zero", "nan", "dimension"])
def test_invalid_artifact_is_rejected(corpus, damage):
    method = "bge-m3"
    prepare_queries(corpus.documents, corpus.image_dir, corpus.captions_path, corpus.index_dir, method, Encoder)
    path = search.prepared_path(corpus.index_dir, method)
    with np.load(path, allow_pickle=False) as data:
        vectors, captions = data["queries"], data["captions"]
        metadata = json.loads(str(data["metadata"].item()))
    if damage == "model":
        metadata["model"] = "wrong model"
    elif damage == "query":
        metadata["queries"][0] = "changed"
    elif damage == "zero":
        vectors[0] = 0
    elif damage == "nan":
        vectors[0, 0] = np.nan
    else:
        captions = captions[:, :1]
    np.savez_compressed(path, queries=vectors, captions=captions, metadata=np.array(json.dumps(metadata)))
    with pytest.raises(PreparationError, match="prepare_queries --method bge-m3"):
        corpus.search_indexed(search.canonical_queries()[0], 2, method)


def test_prepare_uses_local_models_and_corpus_order(corpus):
    prepare_queries(corpus.documents, corpus.image_dir, corpus.captions_path, corpus.index_dir, "bge-m3", Encoder)
    assert Encoder.calls == [("bge-m3", False)]
    with np.load(search.prepared_path(corpus.index_dir, "bge-m3"), allow_pickle=False) as data:
        metadata = json.loads(str(data["metadata"].item()))
        assert metadata["ids"] == ["A", "B"]
        assert metadata["captions"] == ["red person", "blue person"]
        assert data["queries"].shape == (10, 2)
        assert data["captions"].shape == (2, 2)
