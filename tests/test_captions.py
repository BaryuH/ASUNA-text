import csv
import hashlib
import importlib.util
from pathlib import Path

from PIL import Image
import pytest


SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "generate_captions.py"
spec = importlib.util.spec_from_file_location("generate_captions", SCRIPT)
captions = importlib.util.module_from_spec(spec)
spec.loader.exec_module(captions)


@pytest.fixture
def corpus(tmp_path):
    image_dir = tmp_path / "db"
    image_dir.mkdir()
    sources = tmp_path / "sources.csv"
    with sources.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["image_id", "split", "pose_name"])
        for i in range(50):
            image_id = f"image_{i:02}"
            writer.writerow([image_id, "db", "must not be used"])
            Image.new("RGB", (4, 4), (i, 0, 0)).save(image_dir / f"{image_id}.jpg")
        writer.writerow(["query", "query", "must not be used"])
    return sources, image_dir, tmp_path / "captions.csv"


class FakeInputs(dict):
    def to(self, device):
        self.device = device
        return self


class FakeProcessor:
    def __init__(self):
        self.batches = []

    def __call__(self, *, images, return_tensors):
        assert return_tensors == "pt"
        assert all(image.mode == "RGB" for image in images)
        self.batches.append(len(images))
        return FakeInputs(count=len(images))

    def batch_decode(self, tokens, *, skip_special_tokens):
        assert skip_special_tokens
        return ["a generated image caption"] * tokens


class FakeModel:
    def generate(self, *, count, do_sample, num_beams, max_new_tokens):
        assert not do_sample and num_beams == 1 and max_new_tokens == 40
        return count


def test_complete_output_contains_real_image_hashes_and_no_labels(corpus, monkeypatch):
    sources, image_dir, output = corpus
    processor = FakeProcessor()
    monkeypatch.setattr(captions, "load_model", lambda device: (processor, FakeModel()))
    output.write_text("stale partial output", encoding="utf-8")
    assert captions.generate_captions(sources, image_dir, output, batch_size=3) == 50
    with output.open(encoding="utf-8", newline="") as file:
        reader = csv.DictReader(file)
        assert reader.fieldnames == list(captions.FIELDS)
        rows = list(reader)
    assert len(rows) == 50
    assert processor.batches == [3] * 16 + [2]
    for i, row in enumerate(rows):
        image_id = f"image_{i:02}"
        assert row == {"image_id": image_id, "caption": "a generated image caption",
                       "model": captions.MODEL_ID,
                       "image_sha256": hashlib.sha256((image_dir / f"{image_id}.jpg").read_bytes()).hexdigest()}


@pytest.mark.parametrize("problem", ["missing", "corrupt"])
def test_invalid_image_preserves_existing_output_and_does_not_load_model(corpus, monkeypatch, problem):
    sources, image_dir, output = corpus
    image = image_dir / "image_49.jpg"
    if problem == "missing":
        image.unlink()
    else:
        image.write_bytes(b"not an image")
    output.write_text("previous output", encoding="utf-8")
    def unexpected_load(device):
        pytest.fail("model must not load for an invalid corpus")
    monkeypatch.setattr(captions, "load_model", unexpected_load)
    with pytest.raises(ValueError, match="image_49.jpg"):
        captions.generate_captions(sources, image_dir, output)
    assert output.read_text(encoding="utf-8") == "previous output"


def test_incomplete_generation_preserves_existing_output(corpus, monkeypatch):
    sources, image_dir, output = corpus
    class EmptyProcessor(FakeProcessor):
        def batch_decode(self, tokens, *, skip_special_tokens):
            return [""] * tokens
    monkeypatch.setattr(captions, "load_model", lambda device: (EmptyProcessor(), FakeModel()))
    output.write_text("previous output", encoding="utf-8")
    with pytest.raises(ValueError, match="empty captions"):
        captions.generate_captions(sources, image_dir, output)
    assert output.read_text(encoding="utf-8") == "previous output"


def test_rejects_incomplete_or_duplicate_database(corpus):
    sources, _, _ = corpus
    original = sources.read_text(encoding="utf-8-sig")
    lines = original.splitlines()
    sources.write_text("\n".join(lines[:50]), encoding="utf-8")
    with pytest.raises(ValueError, match="Expected 50"):
        captions.database_ids(sources)
    lines[2] = lines[1]
    sources.write_text("\n".join(lines), encoding="utf-8")
    with pytest.raises(ValueError, match="Duplicate"):
        captions.database_ids(sources)
