import csv
import math
import re
import threading
import unicodedata
from collections import Counter
from pathlib import Path

import numpy as np

MODEL_NAME = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
_ID = re.compile(r"^[A-Za-z0-9_-]+$")


def tokenize(text: str) -> list[str]:
    text = unicodedata.normalize("NFKD", text.casefold().replace("đ", "d"))
    text = "".join(char for char in text if not unicodedata.combining(char))
    return re.findall(r"[^\W_]+", text, flags=re.UNICODE)


def load_documents(path: Path, image_dir: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as source:
        rows = list(csv.DictReader(source))
    documents = []
    seen = set()
    for row in rows:
        if row["split"] != "db":
            continue
        image_id = row["image_id"]
        if not _ID.fullmatch(image_id) or image_id in seen:
            raise ValueError(f"Invalid or duplicate database image ID: {image_id!r}")
        if not (image_dir / f"{image_id}.jpg").is_file():
            raise FileNotFoundError(f"Missing database image: {image_id}.jpg")
        seen.add(image_id)
        documents.append(row)
    if not documents:
        raise ValueError("No database documents found")
    return sorted(documents, key=lambda row: row["image_id"])


def document_text(row: dict[str, str]) -> str:
    return " ".join(row.get(field, "") for field in
                    ("pose_name", "pose_id", "image_id", "channel", "view", "notes"))


def default_encoder():
    from sentence_transformers import SentenceTransformer
    return SentenceTransformer(MODEL_NAME, device="cpu")


class SearchIndex:
    def __init__(self, documents, encoder_factory=default_encoder):
        self.documents = documents
        self.encoder_factory = encoder_factory
        self.lock = threading.Lock()
        self.encoder = None
        self.embeddings = None
        self.tokens = [Counter(tokenize(document_text(row))) for row in documents]
        self.lengths = [sum(counts.values()) for counts in self.tokens]
        self.average_length = sum(self.lengths) / len(self.lengths)
        self.document_frequency = Counter(token for counts in self.tokens for token in counts)

    @property
    def ready(self):
        return self.embeddings is not None

    def _initialize(self):
        if self.ready:
            return
        encoder = self.encoder_factory()
        embeddings = np.asarray(encoder.encode([document_text(row) for row in self.documents]), dtype=np.float32)
        if embeddings.ndim != 2 or embeddings.shape[0] != len(self.documents) or not np.isfinite(embeddings).all():
            raise ValueError("Invalid document embeddings")
        norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
        if np.any(norms == 0):
            raise ValueError("Document embeddings must be nonzero")
        self.encoder = encoder
        self.embeddings = embeddings / norms

    def bm25(self, query):
        scores = [0.0] * len(self.documents)
        for token in sorted(set(tokenize(query))):
            frequency = self.document_frequency.get(token, 0)
            if not frequency:
                continue
            idf = math.log(1 + (len(self.documents) - frequency + 0.5) / (frequency + 0.5))
            for i, counts in enumerate(self.tokens):
                count = counts.get(token, 0)
                if count:
                    denominator = count + 1.5 * (1 - 0.75 + 0.75 * self.lengths[i] / self.average_length)
                    scores[i] += idf * count * 2.5 / denominator
        return scores

    def search(self, query, limit):
        # Serializing initialization and inference also protects encoders not safe for concurrent calls.
        with self.lock:
            self._initialize()
            vector = np.asarray(self.encoder.encode([query]), dtype=np.float32)
            if vector.shape != (1, self.embeddings.shape[1]) or not np.isfinite(vector).all():
                raise ValueError("Invalid query embedding")
            norm = np.linalg.norm(vector)
            if norm == 0:
                raise ValueError("Query embedding must be nonzero")
            semantic = (self.embeddings @ (vector[0] / norm)).tolist()
        lexical = self.bm25(query)
        semantic_order = sorted(range(len(self.documents)), key=lambda i: (-semantic[i], self.documents[i]["image_id"]))
        lexical_order = sorted((i for i, score in enumerate(lexical) if score > 0),
                               key=lambda i: (-lexical[i], self.documents[i]["image_id"]))
        semantic_rank = {i: rank for rank, i in enumerate(semantic_order, 1)}
        lexical_rank = {i: rank for rank, i in enumerate(lexical_order, 1)}
        results = []
        for i, row in enumerate(self.documents):
            sr = semantic_rank[i]
            br = lexical_rank.get(i)
            score = 1 / (60 + sr) + (1 / (60 + br) if br is not None else 0)
            results.append({
                "image_id": row["image_id"], "image_url": f"/images/db/{row['image_id']}.jpg",
                "pose_name": row["pose_name"], "channel": row["channel"],
                "video_url": row["video_url"], "timestamp": row["timestamp"],
                "semantic_score": semantic[i], "bm25_score": lexical[i], "rrf_score": score,
                "semantic_rank": sr, "bm25_rank": br,
            })
        results.sort(key=lambda result: (-result["rrf_score"], result["image_id"]))
        return results[:limit]
