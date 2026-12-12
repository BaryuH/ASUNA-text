import csv
import gc
import hashlib
import json
import math
import os
import re
import tempfile
import threading
import unicodedata
from collections import Counter
from pathlib import Path

import numpy as np

from .models import Encoder, MODELS

CAPTION_MODEL = "Salesforce/blip-image-captioning-base"
_ID = re.compile(r"^[A-Za-z0-9_-]+$")


class PreparationError(RuntimeError):
    """The requested retrieval method needs an explicit preparation step."""


def tokenize(text):
    text = unicodedata.normalize("NFKD", text.casefold().replace("đ", "d"))
    return re.findall(r"[^\W_]+", "".join(c for c in text if not unicodedata.combining(c)), flags=re.UNICODE)


def load_documents(path, image_dir):
    with Path(path).open(encoding="utf-8-sig", newline="") as source:
        rows = list(csv.DictReader(source))
    documents, seen = [], set()
    for row in rows:
        if row["split"] != "db":
            continue
        image_id = row["image_id"]
        if not _ID.fullmatch(image_id) or image_id in seen:
            raise ValueError(f"Invalid or duplicate database image ID: {image_id!r}")
        if not (Path(image_dir) / f"{image_id}.jpg").is_file():
            raise FileNotFoundError(f"Missing database image: {image_id}.jpg")
        seen.add(image_id)
        documents.append(row)
    if not documents:
        raise ValueError("No database documents found")
    return sorted(documents, key=lambda row: row["image_id"])


def image_hashes(documents, image_dir):
    hashes = {}
    for row in documents:
        image_id = row["image_id"]
        try:
            hashes[image_id] = hashlib.sha256((Path(image_dir) / f"{image_id}.jpg").read_bytes()).hexdigest()
        except OSError as exc:
            raise PreparationError(f"Cannot read database image {image_id}: {exc}") from exc
    return hashes


def normalize(vectors, rows):
    vectors = np.asarray(vectors, dtype=np.float32)
    if vectors.ndim != 2 or vectors.shape[0] != rows or vectors.shape[1] == 0 or not np.isfinite(vectors).all():
        raise PreparationError("Invalid embedding dimensions or values; rebuild the index.")
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    if np.any(norms == 0) or not np.isfinite(norms).all():
        raise PreparationError("Invalid zero or non-finite embedding; rebuild the index.")
    return vectors / norms


def load_captions(path, hashes):
    instruction = "Generate data/captions.csv with the BLIP caption generation script."
    try:
        with Path(path).open(encoding="utf-8-sig", newline="") as source:
            reader = csv.DictReader(source)
            if not {"image_id", "caption", "model", "image_sha256"}.issubset(reader.fieldnames or []):
                raise PreparationError(f"Invalid captions columns. {instruction}")
            captions = {}
            for row in reader:
                image_id = row["image_id"]
                if image_id in captions or image_id not in hashes or row["model"] != CAPTION_MODEL or row["image_sha256"] != hashes[image_id] or not row["caption"].strip():
                    raise PreparationError(f"Invalid or stale caption for {image_id!r}. {instruction}")
                captions[image_id] = row["caption"].strip()
    except OSError as exc:
        raise PreparationError(f"Captions unavailable: {exc}. {instruction}") from exc
    if set(captions) != set(hashes):
        raise PreparationError(f"Captions do not cover the database images. {instruction}")
    return captions


def index_path(directory, method):
    return Path(directory) / f"{method}.npz"


def build_image_index(documents, image_dir, directory, method, encoder_factory=Encoder):
    if method not in ("pe-core", "siglip2"):
        raise ValueError("Image index model must be pe-core or siglip2")
    hashes = image_hashes(documents, image_dir)
    encoder = encoder_factory(method, download=True)
    try:
        paths = [Path(image_dir) / f"{row['image_id']}.jpg" for row in documents]
        vectors = normalize(encoder.encode_images(paths), len(documents))
    finally:
        del encoder
        gc.collect()
    if hashes != image_hashes(documents, image_dir):
        raise PreparationError("Images changed while indexing; rebuild the index.")
    metadata = json.dumps({"version": 1, "method": method, "model": MODELS[method], "hashes": hashes,
                           "ids": [row["image_id"] for row in documents], "dimension": vectors.shape[1]})
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    temp_name = None
    try:
        with tempfile.NamedTemporaryFile(dir=directory, suffix=".npz", delete=False) as temp:
            temp_name = temp.name
            np.savez_compressed(temp, embeddings=vectors, metadata=np.array(metadata))
            temp.flush()
            os.fsync(temp.fileno())
        os.replace(temp_name, index_path(directory, method))
    finally:
        if temp_name and os.path.exists(temp_name):
            os.unlink(temp_name)


def load_image_index(documents, hashes, directory, method):
    instruction = f"Run python -m backend.build_index --model {method}."
    try:
        with np.load(index_path(directory, method), allow_pickle=False) as data:
            metadata = json.loads(str(data["metadata"].item()))
            vectors = data["embeddings"]
        expected = {"version": 1, "method": method, "model": MODELS[method], "hashes": hashes,
                    "ids": [row["image_id"] for row in documents]}
        if any(metadata.get(key) != value for key, value in expected.items()) or metadata.get("dimension") != (vectors.shape[1] if vectors.ndim == 2 else None):
            raise ValueError("index metadata does not match corpus or model")
        return normalize(vectors, len(documents))
    except (OSError, ValueError, KeyError, TypeError, json.JSONDecodeError, PreparationError) as exc:
        raise PreparationError(f"Missing, invalid or stale {method} image index: {exc}. {instruction}") from exc


class SearchIndex:
    def __init__(self, documents, image_dir, captions_path, index_dir, encoder_factory=Encoder):
        self.documents = documents
        self.image_dir = Path(image_dir)
        self.captions_path = Path(captions_path)
        self.index_dir = Path(index_dir)
        self.encoder_factory = encoder_factory
        self.lock = threading.Lock()
        self.encoder = None
        self.active_method = None
        self.caption_cache = None

    @property
    def ready(self):
        return self.encoder is not None

    def readiness(self):
        return {method: {"model": model, "loaded": self.active_method == method}
                for method, model in MODELS.items()}

    def bm25_available(self):
        try:
            load_captions(self.captions_path, image_hashes(self.documents, self.image_dir))
        except PreparationError:
            return False
        return True

    def _encoder(self, method):
        if self.active_method != method:
            self.encoder = None
            self.active_method = None
            gc.collect()
            try:
                self.encoder = self.encoder_factory(method, download=False)
            except Exception as exc:
                instruction = (f"python -m backend.build_index --model {method}" if method != "bge-m3"
                               else "python -c \"from huggingface_hub import snapshot_download; snapshot_download('BAAI/bge-m3')\"")
                raise PreparationError(f"Cannot load {MODELS[method]} from local model cache: {exc}. Download/prepare it with: {instruction}") from exc
            self.active_method = method
        return self.encoder

    def bm25(self, query, captions):
        tokens = [Counter(tokenize(captions[row["image_id"]])) for row in self.documents]
        lengths = [sum(counts.values()) for counts in tokens]
        average = sum(lengths) / len(lengths)
        scores = [0.0] * len(tokens)
        for token in set(tokenize(query)):
            frequency = sum(token in counts for counts in tokens)
            if not frequency:
                continue
            idf = math.log(1 + (len(tokens) - frequency + 0.5) / (frequency + 0.5))
            for i, counts in enumerate(tokens):
                count = counts.get(token, 0)
                if count:
                    scores[i] += idf * count * 2.5 / (count + 1.5 * (0.25 + 0.75 * lengths[i] / average))
        return scores

    def search(self, query, limit, method="fusion"):
        with self.lock:
            hashes = image_hashes(self.documents, self.image_dir)
            captions = None
            if method in ("bm25", "bge-m3", "fusion"):
                captions = load_captions(self.captions_path, hashes)
            if method == "bm25":
                semantic = None
            else:
                if method in ("bge-m3", "fusion"):
                    encoder = self._encoder("bge-m3")
                    texts = [captions[row["image_id"]] for row in self.documents]
                    key = tuple(texts)
                    if self.caption_cache is None or self.caption_cache[0] != key:
                        self.caption_cache = (key, normalize(encoder.encode_text(texts), len(texts)))
                    embeddings = self.caption_cache[1]
                else:
                    embeddings = load_image_index(self.documents, hashes, self.index_dir, method)
                    encoder = self._encoder(method)
                vector = normalize(encoder.encode_text([query]), 1)
                if vector.shape[1] != embeddings.shape[1]:
                    raise PreparationError(f"Query and index dimensions differ for {method}; rebuild the index.")
                semantic = (embeddings @ vector[0]).tolist()
            lexical = self.bm25(query, captions) if method in ("bm25", "fusion") else [0.0] * len(self.documents)
        order = sorted(range(len(self.documents)), key=lambda i: (-semantic[i], self.documents[i]["image_id"])) if semantic is not None else []
        lexical_order = sorted((i for i, score in enumerate(lexical) if method == "bm25" or score > 0), key=lambda i: (-lexical[i], self.documents[i]["image_id"]))
        semantic_rank = {i: rank for rank, i in enumerate(order, 1)}
        lexical_rank = {i: rank for rank, i in enumerate(lexical_order, 1)}
        results = []
        for i, row in enumerate(self.documents):
            sr, br = semantic_rank.get(i), lexical_rank.get(i)
            score = 1 / (60 + sr) + (1 / (60 + br) if br is not None else 0) if sr is not None else None
            result = {"image_id": row["image_id"], "image_url": f"/images/db/{row['image_id']}.jpg",
                      "pose_name": row["pose_name"], "channel": row["channel"], "video_url": row["video_url"],
                      "timestamp": row["timestamp"], "semantic_score": semantic[i] if semantic is not None else None, "bm25_score": lexical[i],
                      "rrf_score": score, "semantic_rank": sr, "bm25_rank": br}
            if captions is not None:
                result["caption"] = captions[row["image_id"]]
            results.append(result)
        score_key = "rrf_score" if method == "fusion" else "bm25_score" if method == "bm25" else "semantic_score"
        results.sort(key=lambda result: (-result[score_key], result["image_id"]))
        return results[:limit]
