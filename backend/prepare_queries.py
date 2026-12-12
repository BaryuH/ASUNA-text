"""Prepare canonical query and caption embeddings using locally cached models."""
import argparse
import gc
import json
import os
import tempfile
from pathlib import Path

import numpy as np

from .models import Encoder
from .search import (canonical_queries, image_hashes, load_captions, load_documents,
                     normalize, prepared_metadata, prepared_path, PreparationError)


def prepare_queries(documents, image_dir, captions_path, index_dir, method, encoder_factory=Encoder):
    if method not in ("pe-core", "siglip2", "bge-m3"):
        raise ValueError("Unsupported query encoder")
    queries = canonical_queries()
    hashes = image_hashes(documents, image_dir) if method == "bge-m3" else None
    captions = None
    if hashes is not None:
        caption_map = load_captions(captions_path, hashes)
        captions = [caption_map[row["image_id"]] for row in documents]
    encoder = encoder_factory(method, download=False)
    try:
        # Match the free-text endpoint's one-query tokenization, including
        # SigLIP pooling for sentences with different token lengths.
        query_vectors = normalize(np.concatenate([encoder.encode_text([q]) for q in queries]), len(queries))
        caption_vectors = (normalize(encoder.encode_text(captions), len(captions))
                           if captions is not None else None)
    finally:
        del encoder
        gc.collect()
    if caption_vectors is not None and caption_vectors.shape[1] != query_vectors.shape[1]:
        raise PreparationError("Query and caption embedding dimensions differ.")
    if canonical_queries() != queries:
        raise PreparationError("Queries changed during preparation; rerun preparation.")
    if hashes is not None:
        if image_hashes(documents, image_dir) != hashes or load_captions(captions_path, hashes) != caption_map:
            raise PreparationError("Images or captions changed during preparation; rerun preparation.")
    metadata = prepared_metadata(method, queries, documents, captions)
    metadata["dimension"] = query_vectors.shape[1]
    index_dir = Path(index_dir)
    index_dir.mkdir(parents=True, exist_ok=True)
    temp_name = None
    try:
        with tempfile.NamedTemporaryFile(dir=index_dir, suffix=".npz", delete=False) as temp:
            temp_name = temp.name
            arrays = {"queries": query_vectors, "metadata": np.array(json.dumps(metadata))}
            if caption_vectors is not None:
                arrays["captions"] = caption_vectors
            np.savez_compressed(temp, **arrays)
            temp.flush()
            os.fsync(temp.fileno())
        os.replace(temp_name, prepared_path(index_dir, method))
    finally:
        if temp_name and os.path.exists(temp_name):
            os.unlink(temp_name)


def main():
    root = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--method", required=True, choices=("pe-core", "siglip2", "bge-m3"))
    parser.add_argument("--sources", type=Path, default=root / "data" / "sources.csv")
    parser.add_argument("--image-dir", type=Path, default=root / "data" / "raw_images" / "db")
    parser.add_argument("--captions", type=Path, default=root / "data" / "captions.csv")
    parser.add_argument("--index-dir", type=Path, default=root / "data" / "indexes")
    args = parser.parse_args()
    documents = load_documents(args.sources, args.image_dir)
    prepare_queries(documents, args.image_dir, args.captions, args.index_dir, args.method)
    print(f"Prepared {args.method} query vectors in {args.index_dir}")


if __name__ == "__main__":
    main()
