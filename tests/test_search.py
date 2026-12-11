import csv
import math

import numpy as np
import pytest
from fastapi.testclient import TestClient

from backend.main import create_app
from backend.search import SearchIndex, load_documents, tokenize


def row(image_id, pose, split="db"):
    return {"image_id": image_id, "split": split, "pose_id": image_id[:3],
            "pose_name": pose, "channel": "Yoga", "view": "side", "notes": "",
            "video_url": "https://example.com/video", "timestamp": "0:10"}


class FakeEncoder:
    def encode(self, texts):
        vectors = []
        for text in texts:
            if text.startswith("Rắn") or text == "semantic":
                vectors.append([1.0, 0.0])
            elif text.startswith("Chiến"):
                vectors.append([0.0, 1.0])
            else:
                vectors.append([0.8, 0.6])
        return np.array(vectors, dtype=np.float32)


@pytest.fixture
def index():
    return SearchIndex([row("P01_01", "Rắn hổ mang (Cobra)"),
                        row("P02_01", "Chiến binh (Warrior)"),
                        row("P03_01", "Cái cây (Tree)")], FakeEncoder)


def test_vietnamese_bm25_normalizes_accents_and_d(index):
    assert tokenize("ĐỨNG đứng") == ["dung", "dung"]
    scores = index.bm25("ran ho mang")
    assert scores[0] > 0
    assert scores[1:] == [0, 0]
    assert index.bm25("rắn hổ mang") == scores


def test_semantic_rrf_and_limit(index):
    results = index.search("semantic", 2)
    assert [item["image_id"] for item in results] == ["P01_01", "P03_01"]
    assert results[0]["semantic_score"] == pytest.approx(1)
    assert results[0]["semantic_rank"] == 1
    assert results[0]["bm25_rank"] is None
    assert results[0]["rrf_score"] == pytest.approx(1 / 61)
    fused = index.search("chien binh", 3)
    warrior = next(item for item in fused if item["image_id"] == "P02_01")
    assert warrior["bm25_rank"] == 1
    assert warrior["rrf_score"] == pytest.approx(1 / (60 + warrior["semantic_rank"]) + 1 / 61)
    assert all(math.isfinite(item["rrf_score"]) for item in fused)


def test_lexical_no_match_has_no_bm25_rank(index):
    results = index.search("semantic", 3)
    assert all(item["bm25_score"] == 0 and item["bm25_rank"] is None for item in results)


def test_load_only_db_and_missing_image(tmp_path):
    rows = [row("P01_01", "Cobra"), row("Q01", "query", "query")]
    source = tmp_path / "sources.csv"
    with source.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    (tmp_path / "P01_01.jpg").write_bytes(b"image")
    assert [item["image_id"] for item in load_documents(source, tmp_path)] == ["P01_01"]
    (tmp_path / "P01_01.jpg").unlink()
    with pytest.raises(FileNotFoundError):
        load_documents(source, tmp_path)


def test_api_health_validation_and_images(index, tmp_path):
    (tmp_path / "P01_01.jpg").write_bytes(b"real image")
    (tmp_path / "Q01.jpg").write_bytes(b"query image")
    client = TestClient(create_app(index, tmp_path, tmp_path))
    health = client.get("/api/health").json()
    assert health["corpus_size"] == 3 and health["ready"] is False
    assert index.encoder is None
    for body in ({"query": " "}, {"query": "x", "limit": 0},
                 {"query": "x", "limit": 51}, {"query": "x", "limit": "2"},
                 {"query": 123}):
        response = client.post("/api/search", json=body)
        assert response.status_code == 422 and "detail" in response.json()
    response = client.post("/api/search", json={"query": "semantic", "limit": 1})
    assert response.status_code == 200
    assert response.json()["results"][0]["image_url"] == "/images/db/P01_01.jpg"
    assert client.get("/api/health").json()["ready"] is True
    assert client.get("/images/db/P01_01.jpg").content == b"real image"
    assert client.get("/images/db/Q01.jpg").status_code == 404
    assert client.get("/images/db/P01_01.png").status_code == 404
