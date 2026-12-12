import csv
import hashlib
import threading

import backend.search as search_module

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from backend.main import create_app
from backend.search import (CAPTION_MODEL, PreparationError, SearchIndex,
                            build_image_index, load_documents, tokenize)


class FakeEncoder:
    calls = []

    def __init__(self, method, download=False):
        self.method = method

    def encode_text(self, texts):
        self.calls.append((self.method, list(texts)))
        return np.array([[0, 1] if "blue" in text else [1, 0] for text in texts], dtype=np.float32)

    def encode_images(self, paths):
        # Separate image encoders intentionally reverse their rankings.
        return np.array([[1, 0], [0, 1]] if self.method == "pe-core" else [[0, 1], [1, 0]], dtype=np.float32)


@pytest.fixture
def corpus(tmp_path):
    image_dir = tmp_path / "images"
    image_dir.mkdir()
    docs = []
    for image_id, color in (("A", "red"), ("B", "blue")):
        Image.new("RGB", (2, 2), color).save(image_dir / f"{image_id}.jpg")
        docs.append({"image_id": image_id, "split": "db", "pose_name": "secretlabel",
                     "channel": "secretchannel", "video_url": "https://example.com", "timestamp": "1:00"})
    captions_path = tmp_path / "captions.csv"
    with captions_path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=["image_id", "caption", "model", "image_sha256"])
        writer.writeheader()
        for doc, caption in zip(docs, ["red person", "blue person"]):
            writer.writerow({"image_id": doc["image_id"], "caption": caption, "model": CAPTION_MODEL,
                             "image_sha256": hashlib.sha256((image_dir / f"{doc['image_id']}.jpg").read_bytes()).hexdigest()})
    FakeEncoder.calls.clear()
    index = SearchIndex(docs, image_dir, captions_path, tmp_path / "indexes", FakeEncoder)
    return index, tmp_path

def test_dataset_metadata_and_query_image_allowlist(corpus):
    index, tmp_path = corpus
    metadata = tmp_path / "sources.csv"
    query_dir = tmp_path / "query"
    query_dir.mkdir()
    rows = [
        {"image_id": "A", "split": "db", "pose_id": "P1", "pose_name": "Tư thế"},
        {"image_id": "Q1", "split": "query", "pose_id": "P1", "pose_name": "Tư thế"},
        {"image_id": "../secret", "split": "query", "pose_id": "P1", "pose_name": "Tư thế"},
    ]
    with metadata.open("w", encoding="utf-8-sig", newline="") as source:
        writer = csv.DictWriter(source, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    (query_dir / "Q1.jpg").write_bytes(b"query image")
    (query_dir / "other.jpg").write_bytes(b"not listed")
    client = TestClient(create_app(index, index.image_dir, tmp_path, metadata, query_dir))
    items = client.get("/api/dataset").json()["items"]
    assert [item["image_id"] for item in items] == ["A", "Q1"]
    assert items[1] == {"image_id": "Q1", "split": "query", "pose_id": "P1",
                        "pose_name": "Tư thế", "image_url": "/images/query/Q1.jpg"}
    assert client.get(items[0]["image_url"]).status_code == 200
    assert client.get(items[1]["image_url"]).content == b"query image"
    assert client.get("/images/query/other.jpg").status_code == 404
    assert client.get("/images/db/Q1.jpg").status_code == 404
    assert not FakeEncoder.calls



def test_fusion_uses_only_captions(corpus):
    index, _ = corpus
    assert tokenize("ĐỨNG đứng") == ["dung", "dung"]
    results = index.search("blue", 2)
    assert results[0]["image_id"] == "B"
    assert results[0]["bm25_rank"] == 1
    assert results[0]["rrf_score"] == pytest.approx(2 / 61)
    assert FakeEncoder.calls[0] == ("bge-m3", ["red person", "blue person"])
    results = index.search("secretlabel", 2)
    assert all(result["bm25_score"] == 0 and result["bm25_rank"] is None for result in results)
    assert index.search("blue", 1, "bge-m3")[0]["image_id"] == "B"


def test_bm25_ranks_captions_without_encoder_or_indexes(corpus):
    index, _ = corpus
    def no_encoder(*args, **kwargs):
        pytest.fail("BM25 must not construct an encoder")
    index.encoder_factory = no_encoder
    results = index.search("blue", 2, "bm25")
    assert [row["image_id"] for row in results] == ["B", "A"]
    assert results[0]["bm25_score"] > results[1]["bm25_score"] == 0
    assert [row["bm25_rank"] for row in results] == [1, 2]
    assert all(row["semantic_score"] is None and row["semantic_rank"] is None
               and row["rrf_score"] is None for row in results)
    assert [row["image_id"] for row in index.search("person", 2, "bm25")] == ["A", "B"]
    assert [row["image_id"] for row in index.search("missing", 2, "bm25")] == ["A", "B"]
    assert not FakeEncoder.calls and index.encoder is None


def test_bm25_api_and_availability_without_model(corpus):
    index, tmp_path = corpus
    def no_encoder(*args, **kwargs):
        pytest.fail("BM25 must not construct an encoder")
    index.encoder_factory = no_encoder
    client = TestClient(create_app(index, index.image_dir, tmp_path))
    assert client.get("/api/health").json()["bm25_available"] is True
    response = client.post("/api/search", json={"query": "blue", "method": "bm25", "limit": 2})
    assert response.status_code == 200
    assert response.json()["method"] == "bm25"
    first = response.json()["results"][0]
    assert first["image_id"] == "B" and first["bm25_score"] > 0
    assert first["semantic_score"] is None and first["semantic_rank"] is None and first["rrf_score"] is None
    (index.image_dir / "A.jpg").write_bytes(b"changed")
    assert client.get("/api/health").json()["bm25_available"] is False
    assert client.post("/api/search", json={"query": "blue", "method": "bm25"}).status_code == 503


def test_individual_image_indexes_and_stale_cache(corpus):
    index, _ = corpus
    for method in ("pe-core", "siglip2"):
        build_image_index(index.documents, index.image_dir, index.index_dir, method, FakeEncoder)
    assert index.search("red", 1, "pe-core")[0]["image_id"] == "A"
    assert index.search("red", 1, "siglip2")[0]["image_id"] == "B"
    (index.image_dir / "A.jpg").write_bytes(b"changed")
    with pytest.raises(PreparationError, match="stale"):
        index.search("red", 1, "pe-core")
    with pytest.raises(PreparationError, match="stale caption"):
        index.search("red", 1, "fusion")


def test_missing_index_and_captions_are_actionable(corpus):
    index, _ = corpus
    with pytest.raises(PreparationError, match="build_index"):
        index.search("red", 1, "siglip2")
    index.captions_path.unlink()
    with pytest.raises(PreparationError, match="BLIP"):
        index.search("red", 1)


def test_only_db_documents(corpus):
    index, tmp_path = corpus
    source = tmp_path / "sources.csv"
    rows = index.documents + [{**index.documents[0], "image_id": "query", "split": "query"}]
    with source.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    assert [row["image_id"] for row in load_documents(source, index.image_dir)] == ["A", "B"]
    (index.image_dir / "A.jpg").unlink()
    with pytest.raises(FileNotFoundError):
        load_documents(source, index.image_dir)


def test_api_health_validation_images_and_errors(corpus):
    index, tmp_path = corpus
    client = TestClient(create_app(index, index.image_dir, tmp_path))
    health = client.get("/api/health").json()
    assert health["corpus_size"] == 2 and not health["ready"]
    assert all(not item["loaded"] for item in health["models"].values())
    assert index.encoder is None
    for body in ({"query": " "}, {"query": "x", "limit": 0}, {"query": "x", "limit": 51},
                 {"query": "x", "limit": "2"}, {"query": 123}, {"query": "x", "method": "other"}):
        assert client.post("/api/search", json=body).status_code == 422
    assert client.post("/api/search", json={"query": "x", "method": "pe-core"}).status_code == 503
    response = client.post("/api/search", json={"query": "blue", "limit": 1})
    assert response.status_code == 200
    assert response.json()["method"] == "fusion"
    assert response.json()["results"][0]["image_url"] == "/images/db/B.jpg"
    assert client.get("/api/health").json()["models"]["bge-m3"]["loaded"]
    assert client.get("/images/db/A.jpg").status_code == 200
    assert client.get("/images/db/query.jpg").status_code == 404
    assert client.get("/images/db/A.png").status_code == 404


def test_cached_assets_are_reused_and_invalidated(corpus, monkeypatch):
    index, _ = corpus
    build_image_index(index.documents, index.image_dir, index.index_dir, "pe-core", FakeEncoder)
    calls = {"hashes": 0, "captions": 0, "index": 0}
    for name, key in (("image_hashes", "hashes"), ("load_captions", "captions"),
                      ("load_image_index", "index")):
        original = getattr(search_module, name)
        def counted(*args, _original=original, _key=key, **kwargs):
            calls[_key] += 1
            return _original(*args, **kwargs)
        monkeypatch.setattr(search_module, name, counted)
    index.search("blue", 1, "bm25")
    index.search("red", 1, "pe-core")
    index.search("blue", 1, "bm25")
    index.search("red", 1, "pe-core")
    assert index.bm25_available()
    assert calls == {"hashes": 1, "captions": 1, "index": 1}
    captions = index.captions_path.read_text(encoding="utf-8")
    index.captions_path.write_text(captions.replace("blue person", "green person"), encoding="utf-8")
    assert index.search("green", 1, "bm25")[0]["image_id"] == "B"
    assert calls["captions"] == 2
    (index.index_dir / "pe-core.npz").write_bytes(b"invalid")
    with pytest.raises(PreparationError, match="invalid or stale"):
        index.search("red", 1, "pe-core")
    assert calls["index"] == 2
    (index.image_dir / "A.jpg").unlink()
    with pytest.raises(PreparationError, match="Cannot read database image"):
        index.search("blue", 1, "bm25")


def test_bm25_and_health_do_not_wait_for_neural_encoder(corpus):
    index, _ = corpus
    entered, release, completed = threading.Event(), threading.Event(), threading.Event()
    errors = []
    class BlockingEncoder(FakeEncoder):
        def encode_text(self, texts):
            if len(texts) == 1:
                entered.set()
                if not release.wait(5):
                    raise RuntimeError("encoder was not released")
            return super().encode_text(texts)
    index.encoder_factory = BlockingEncoder
    assert index.bm25_available()
    def neural_search():
        try:
            index.search("blue", 1, "fusion")
        except Exception as exc:
            errors.append(exc)
    def lexical_search():
        try:
            assert index.bm25_available()
            assert index.search("blue", 1, "bm25")[0]["image_id"] == "B"
        except Exception as exc:
            errors.append(exc)
        finally:
            completed.set()
    neural = threading.Thread(target=neural_search)
    neural.start()
    try:
        assert entered.wait(5)
        lexical = threading.Thread(target=lexical_search)
        lexical.start()
        assert completed.wait(5)
    finally:
        release.set()
        neural.join()
        if "lexical" in locals():
            lexical.join()
    assert not errors


def test_query_vectors_survive_model_switches_and_are_model_specific(corpus):
    index, _ = corpus
    for method in ("pe-core", "siglip2"):
        build_image_index(index.documents, index.image_dir, index.index_dir, method, FakeEncoder)

    class DifferentTextEncoder(FakeEncoder):
        def encode_text(self, texts):
            vectors = super().encode_text(texts)
            return vectors[:, ::-1] if self.method == "siglip2" else vectors

    index.encoder_factory = DifferentTextEncoder
    assert index.search("red", 1, "pe-core")[0]["image_id"] == "A"
    assert index.search("red", 1, "siglip2")[0]["image_id"] == "A"
    assert index.search("blue", 1, "bge-m3")[0]["image_id"] == "B"

    def no_encoder(*args, **kwargs):
        pytest.fail("Cached queries must not load or call an encoder")

    index.encoder = None
    index.active_method = None
    index.encoder_factory = no_encoder
    assert index.search("red", 1, "pe-core")[0]["image_id"] == "A"
    assert index.search("red", 1, "siglip2")[0]["image_id"] == "A"
    fusion = index.search("blue", 1, "fusion")[0]
    assert fusion["image_id"] == "B"
    assert fusion["rrf_score"] == pytest.approx(2 / 61)


def test_preset_queries_are_available_and_searchable(corpus):
    index, tmp_path = corpus
    client = TestClient(create_app(index, index.image_dir, tmp_path))
    response = client.get("/api/queries")
    assert response.status_code == 200
    queries = response.json()["queries"]
    assert [item["query_id"] for item in queries] == [f"Q{i:02}" for i in range(1, 11)]
    assert "one leg" in queries[6]["query"]
    result = client.post("/api/search", json={"query": queries[6]["query"], "method": "bm25"})
    assert result.status_code == 200
    assert [item["image_id"] for item in result.json()["results"]] == ["A", "B"]
