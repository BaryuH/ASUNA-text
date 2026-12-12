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
from collections import Counter, OrderedDict
from pathlib import Path

import numpy as np

from .models import Encoder, MODELS

CAPTION_MODEL = "Salesforce/blip-image-captioning-base"
_ID = re.compile(r"^[A-Za-z0-9_-]+$")
QUERY_PATH = Path(__file__).resolve().parent.parent / "data" / "validation_queries.csv"


def canonical_queries():
    try:
        with QUERY_PATH.open(encoding="utf-8-sig", newline="") as source:
            rows = list(csv.DictReader(source))
        if ([row["query_id"] for row in rows] != [f"Q{i:02}" for i in range(1, 11)]
                or any(not row["query"].strip() for row in rows)
                or len({row["query"] for row in rows}) != 10):
            raise ValueError("expected ten distinct canonical queries Q01–Q10")
        return [row["query"] for row in rows]
    except (OSError, KeyError, ValueError) as exc:
        raise PreparationError(f"Cannot read canonical queries: {exc}") from exc


def prepared_path(directory, method):
    return Path(directory) / f"queries-{method}.npz"


def prepared_metadata(method, queries, documents, captions):
    return {"version": 1, "method": method, "model": MODELS[method], "queries": queries,
            "ids": [row["image_id"] for row in documents] if captions is not None else [],
            "captions": captions if captions is not None else []}


def load_prepared(directory, method, queries, documents, captions):
    instruction = f"Run python -m backend.prepare_queries --method {method}."
    try:
        with np.load(prepared_path(directory, method), allow_pickle=False) as data:
            metadata = json.loads(str(data["metadata"].item()))
            vectors = data["queries"]
            caption_vectors = data["captions"] if captions is not None else None
        expected = prepared_metadata(method, queries, documents, captions)
        if any(metadata.get(key) != value for key, value in expected.items()):
            raise ValueError("metadata does not match model, queries or captions")
        vectors = normalize(vectors, len(queries))
        if metadata.get("dimension") != vectors.shape[1]:
            raise ValueError("query dimension does not match metadata")
        if caption_vectors is not None:
            caption_vectors = normalize(caption_vectors, len(documents))
            if caption_vectors.shape[1] != vectors.shape[1]:
                raise ValueError("caption and query dimensions differ")
            caption_vectors.setflags(write=False)
        vectors.setflags(write=False)
        return vectors, caption_vectors
    except (OSError, ValueError, KeyError, TypeError, json.JSONDecodeError, PreparationError) as exc:
        raise PreparationError(f"Missing, invalid or stale {method} prepared queries: {exc}. {instruction}") from exc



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
        self.asset_lock = threading.Lock()
        self.encoder = None
        self.active_method = None
        self.caption_cache = None
        self._hash_cache = None
        self._captions_cache = None
        self._index_cache = {}
        self._prepared_cache = {}
        self.query_cache = OrderedDict()

    @staticmethod
    def _fingerprint(path):
        try:
            stat = path.stat()
        except FileNotFoundError:
            return None
        except OSError as exc:
            raise PreparationError(f"Cannot stat {path}: {exc}") from exc
        return (stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns)

    def _hashes(self):
        paths = [self.image_dir / f"{row['image_id']}.jpg" for row in self.documents]
        fingerprint = tuple(self._fingerprint(path) for path in paths)
        if self._hash_cache is None or self._hash_cache[0] != fingerprint:
            hashes = image_hashes(self.documents, self.image_dir)
            if tuple(self._fingerprint(path) for path in paths) != fingerprint:
                raise PreparationError("Images changed while reading; retry the search.")
            self._hash_cache = (fingerprint, hashes)
        return self._hash_cache[1]

    def _captions(self, hashes):
        fingerprint = self._fingerprint(self.captions_path)
        key = (fingerprint, tuple(hashes.items()))
        if self._captions_cache is None or self._captions_cache[0] != key:
            captions = load_captions(self.captions_path, hashes)
            if self._fingerprint(self.captions_path) != fingerprint:
                raise PreparationError("Captions changed while reading; retry the search.")
            tokens = [Counter(tokenize(captions[row["image_id"]])) for row in self.documents]
            lengths = [sum(counts.values()) for counts in tokens]
            frequencies = Counter(token for counts in tokens for token in counts)
            self._captions_cache = (key, captions, tokens, lengths, frequencies)
        return self._captions_cache

    def _image_index(self, hashes, method):
        path = index_path(self.index_dir, method)
        fingerprint = self._fingerprint(path)
        key = (fingerprint, tuple(hashes.items()))
        cached = self._index_cache.get(method)
        if cached is None or cached[0] != key:
            embeddings = load_image_index(self.documents, hashes, self.index_dir, method)
            if self._fingerprint(path) != fingerprint:
                raise PreparationError(f"{method} image index changed while reading; retry the search.")
            cached = (key, embeddings)
            self._index_cache[method] = cached
        return cached[1]

    def _prepared(self, method, queries, captions):
        path = prepared_path(self.index_dir, method)
        fingerprint = self._fingerprint(path)
        key = (fingerprint, tuple(queries), tuple(captions) if captions is not None else None,
               tuple(row["image_id"] for row in self.documents) if captions is not None else None)
        cached = self._prepared_cache.get(method)
        if cached is None or cached[0] != key:
            vectors = load_prepared(self.index_dir, method, queries, self.documents, captions)
            if self._fingerprint(path) != fingerprint:
                raise PreparationError(f"{method} prepared queries changed while reading; retry the search.")
            cached = (key, vectors)
            self._prepared_cache[method] = cached
        return cached[1]

    @property
    def ready(self):
        return self.encoder is not None

    def readiness(self):
        return {method: {"model": model, "loaded": self.active_method == method}
                for method, model in MODELS.items()}

    def bm25_available(self):
        try:
            with self.asset_lock:
                self._captions(self._hashes())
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
        _, _, tokens, lengths, frequencies = captions
        average = sum(lengths) / len(lengths)
        scores = [0.0] * len(tokens)
        for token in set(tokenize(query)):
            frequency = frequencies.get(token, 0)
            if not frequency:
                continue
            idf = math.log(1 + (len(tokens) - frequency + 0.5) / (frequency + 0.5))
            for i, counts in enumerate(tokens):
                count = counts.get(token, 0)
                if count:
                    scores[i] += idf * count * 2.5 / (count + 1.5 * (0.25 + 0.75 * lengths[i] / average))
        return scores

    def search(self, query, limit, method="fusion"):
        return self._search(query, limit, method, indexed=False)

    def search_indexed(self, query, limit, method="fusion"):
        return self._search(query, limit, method, indexed=True)

    def _search(self, query, limit, method, indexed):
        with self.asset_lock:
            hashes = self._hashes()
            caption_data = self._captions(hashes) if method in ("bm25", "bge-m3", "fusion") else None
            embeddings = self._image_index(hashes, method) if method in ("pe-core", "siglip2") else None
            prepared = None
            if indexed and method != "bm25":
                queries = canonical_queries()
                try:
                    query_number = queries.index(query)
                except ValueError as exc:
                    raise PreparationError("Indexed search requires an exact canonical query.") from exc
                backbone = "bge-m3" if method in ("bge-m3", "fusion") else method
                texts = ([caption_data[1][row["image_id"]] for row in self.documents]
                         if backbone == "bge-m3" else None)
                prepared = self._prepared(backbone, queries, texts)
        captions = caption_data[1] if caption_data is not None else None
        lexical = self.bm25(query, caption_data) if method in ("bm25", "fusion") else [0.0] * len(self.documents)
        semantic = None
        if method != "bm25":
            backbone = "bge-m3" if method in ("bge-m3", "fusion") else method
            if indexed:
                vectors, caption_vectors = prepared
                vector = vectors[query_number:query_number + 1]
                if backbone == "bge-m3":
                    embeddings = caption_vectors
            else:
                with self.lock:
                    if backbone == "bge-m3":
                        texts = [captions[row["image_id"]] for row in self.documents]
                        key = tuple(texts)
                        if self.caption_cache is None or self.caption_cache[0] != key:
                            encoder = self._encoder(backbone)
                            self.caption_cache = (key, normalize(encoder.encode_text(texts), len(texts)))
                        embeddings = self.caption_cache[1]
                    cache_key = (backbone, query)
                    vector = self.query_cache.get(cache_key)
                    if vector is None:
                        vector = normalize(self._encoder(backbone).encode_text([query]), 1)
                    self.query_cache[cache_key] = vector
                    self.query_cache.move_to_end(cache_key)
                    if len(self.query_cache) > 128:
                        self.query_cache.popitem(last=False)
            if vector.shape[1] != embeddings.shape[1]:
                raise PreparationError(f"Query and index dimensions differ for {method}; rebuild the index and run python -m backend.prepare_queries --method {backbone}.")
            semantic = (embeddings @ vector[0]).tolist()
        order = sorted(range(len(self.documents)), key=lambda i: (-semantic[i], self.documents[i]["image_id"])) if semantic is not None else []
        lexical_order = sorted((i for i, score in enumerate(lexical) if method == "bm25" or score > 0), key=lambda i: (-lexical[i], self.documents[i]["image_id"]))
        semantic_rank = {i: rank for rank, i in enumerate(order, 1)}
        lexical_rank = {i: rank for rank, i in enumerate(lexical_order, 1)}
        def score(i):
            sr, br = semantic_rank.get(i), lexical_rank.get(i)
            if method == "fusion":
                return 1 / (60 + sr) + (1 / (60 + br) if br is not None else 0)
            return lexical[i] if method == "bm25" else semantic[i]
        selected = sorted(range(len(self.documents)), key=lambda i: (-score(i), self.documents[i]["image_id"]))[:limit]
        results = []
        for i in selected:
            row = self.documents[i]
            sr, br = semantic_rank.get(i), lexical_rank.get(i)
            rrf = 1 / (60 + sr) + (1 / (60 + br) if br is not None else 0) if sr is not None else None
            result = {"image_id": row["image_id"], "image_url": f"/images/db/{row['image_id']}.jpg",
                      "pose_name": row["pose_name"], "channel": row["channel"], "video_url": row["video_url"],
                      "timestamp": row["timestamp"], "semantic_score": semantic[i] if semantic is not None else None, "bm25_score": lexical[i],
                      "rrf_score": rrf, "semantic_rank": sr, "bm25_rank": br}
            if captions is not None:
                result["caption"] = captions[row["image_id"]]
            results.append(result)
        return results
