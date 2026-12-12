#!/usr/bin/env python3
"""Generate image-only BLIP captions for the complete database corpus."""

import argparse
import csv
import hashlib
import io
import os
from pathlib import Path
import tempfile

from PIL import Image, UnidentifiedImageError

MODEL_ID = "Salesforce/blip-image-captioning-base"
ROOT = Path(__file__).resolve().parents[1]
FIELDS = ("image_id", "caption", "model", "image_sha256")
EXPECTED_DATABASE_SIZE = 50


def database_ids(sources_path):
    with Path(sources_path).open(encoding="utf-8-sig", newline="") as source:
        reader = csv.DictReader(source)
        if not reader.fieldnames or not {"image_id", "split"}.issubset(reader.fieldnames):
            raise ValueError(f"{sources_path} must contain image_id and split columns")
        ids = [row["image_id"] for row in reader if row["split"] == "db"]
    if len(ids) != EXPECTED_DATABASE_SIZE:
        raise ValueError(f"Expected {EXPECTED_DATABASE_SIZE} db records in {sources_path}; found {len(ids)}")
    if any(not image_id or Path(image_id).name != image_id or image_id in (".", "..") or "\\" in image_id for image_id in ids):
        raise ValueError("Database image IDs must be nonempty filenames without path separators")
    if len(set(ids)) != len(ids):
        raise ValueError("Duplicate database image IDs in sources.csv")
    return ids


def read_image(path):
    try:
        data = path.read_bytes()
        with Image.open(io.BytesIO(data)) as image:
            rgb = image.convert("RGB")
            rgb.load()
        return rgb, hashlib.sha256(data).hexdigest()
    except (OSError, ValueError, UnidentifiedImageError) as exc:
        raise ValueError(f"Cannot read database image {path}: {exc}") from exc


def load_model(device):
    import torch
    from transformers import BlipForConditionalGeneration, BlipProcessor

    if device == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA was requested but is not available; use --device cpu or configure CUDA")
    processor = BlipProcessor.from_pretrained(MODEL_ID)
    model = BlipForConditionalGeneration.from_pretrained(MODEL_ID).to(device)
    model.eval()
    return processor, model


def generate_captions(sources_path, image_dir, output_path, device="cpu", batch_size=1):
    import torch

    if batch_size < 1:
        raise ValueError("Batch size must be at least 1")
    if device not in ("cpu", "cuda"):
        raise ValueError("Device must be cpu or cuda")
    ids = database_ids(sources_path)
    image_dir = Path(image_dir)
    # Validate the entire corpus before loading or downloading the model.
    for image_id in ids:
        image, _ = read_image(image_dir / f"{image_id}.jpg")
        image.close()

    processor, model = load_model(device)
    rows = []
    for start in range(0, len(ids), batch_size):
        batch_ids = ids[start:start + batch_size]
        images, hashes = [], []
        try:
            for image_id in batch_ids:
                image, digest = read_image(image_dir / f"{image_id}.jpg")
                images.append(image)
                hashes.append(digest)
            inputs = processor(images=images, return_tensors="pt").to(device)
            with torch.inference_mode():
                tokens = model.generate(**inputs, do_sample=False, num_beams=1, max_new_tokens=40)
            captions = processor.batch_decode(tokens, skip_special_tokens=True)
            if len(captions) != len(batch_ids) or any(not caption.strip() for caption in captions):
                raise ValueError("BLIP returned missing or empty captions; output was not written")
            rows.extend(dict(zip(FIELDS, (image_id, caption.strip(), MODEL_ID, digest)))
                        for image_id, caption, digest in zip(batch_ids, captions, hashes))
        finally:
            for image in images:
                image.close()

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", newline="", dir=output_path.parent,
                                         prefix=f".{output_path.name}.", suffix=".tmp", delete=False) as output:
            temp_path = Path(output.name)
            writer = csv.DictWriter(output, fieldnames=FIELDS)
            writer.writeheader()
            writer.writerows(rows)
            output.flush()
            os.fsync(output.fileno())
        os.replace(temp_path, output_path)
    finally:
        if temp_path is not None:
            temp_path.unlink(missing_ok=True)
    return len(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sources", type=Path, default=ROOT / "data" / "sources.csv")
    parser.add_argument("--image-dir", type=Path, default=ROOT / "data" / "raw_images" / "db")
    parser.add_argument("--output", type=Path, default=ROOT / "data" / "captions.csv")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--batch-size", type=int, default=1)
    args = parser.parse_args()
    try:
        count = generate_captions(args.sources, args.image_dir, args.output, args.device, args.batch_size)
    except (OSError, ValueError, ImportError, RuntimeError) as exc:
        parser.exit(1, f"Caption generation failed: {exc}\n")
    print(f"Wrote {count} BLIP captions to {args.output}")


if __name__ == "__main__":
    main()
