"""Lazy adapters for the three retrieval models."""
import json
import os
from pathlib import Path

import numpy as np

MODELS = {
    "pe-core": "timm/PE-Core-bigG-14-448",
    "siglip2": "google/siglip2-giant-opt-patch16-384",
    "bge-m3": "BAAI/bge-m3",
}


def device_name():
    return os.environ.get("RETRIEVAL_DEVICE", "cpu")


def load_pe_text_tower(snapshot):
    """Load only the PE-Core text tower from its matching OpenCLIP checkpoint."""
    from open_clip.model import _build_text_tower
    from safetensors import safe_open

    snapshot = Path(snapshot)
    with (snapshot / "open_clip_config.json").open(encoding="utf-8") as file:
        config = json.load(file)["model_cfg"]
    if not config.get("custom_text"):
        raise ValueError("PE-Core checkpoint does not have a separate text tower")
    tower = _build_text_tower(config["embed_dim"], config["text_cfg"],
                              quick_gelu=config.get("quick_gelu", False))
    with safe_open(str(snapshot / "open_clip_model.safetensors"), framework="pt", device="cpu") as checkpoint:
        weights = {key.removeprefix("text."): checkpoint.get_tensor(key)
                   for key in checkpoint.keys() if key.startswith("text.")}
    tower.load_state_dict(weights, strict=True, assign=True)
    return tower


class Encoder:
    def __init__(self, method, download=False):
        import torch
        self.torch = torch
        self.device = device_name()
        self.method = method
        model_id = MODELS[method]
        if method == "pe-core":
            import open_clip
            from huggingface_hub import snapshot_download
            # Resolving the snapshot first makes serving strictly offline. Index building
            # is the explicit preparation step and may download missing weights.
            snapshot = snapshot_download(model_id, local_files_only=not download,
                                         allow_patterns=["*.json", "*.txt", "*.model", "*.safetensors"])
            model_path = "local-dir:" + str(Path(snapshot))
            self.text_only = not download
            if self.text_only:
                self.model = load_pe_text_tower(snapshot).to(self.device)
            else:
                self.model, _, self.preprocess = open_clip.create_model_and_transforms(model_path, device=self.device)
            self.tokenizer = open_clip.get_tokenizer(model_path)
        elif method == "siglip2":
            from transformers import AutoModel, AutoProcessor, SiglipConfig, SiglipTextModel
            self.processor = AutoProcessor.from_pretrained(model_id, local_files_only=not download)
            self.text_only = not download
            if self.text_only:
                config = SiglipConfig.from_pretrained(model_id, local_files_only=True).text_config
                self.model, info = SiglipTextModel.from_pretrained(
                    model_id, config=config, local_files_only=True, output_loading_info=True)
                if info["missing_keys"] or info["mismatched_keys"]:
                    raise ValueError("SigLIP 2 text tower checkpoint is incomplete")
                self.model = self.model.to(self.device)
            else:
                self.model = AutoModel.from_pretrained(model_id, local_files_only=False).to(self.device)
        else:
            from sentence_transformers import SentenceTransformer
            self.model = SentenceTransformer(model_id, device=self.device, local_files_only=not download)
        self.model.eval()

    def encode_text(self, texts):
        if self.method == "bge-m3":
            return np.asarray(self.model.encode(texts, batch_size=8, show_progress_bar=False), dtype=np.float32)
        with self.torch.inference_mode():
            if self.method == "pe-core":
                tokens = self.tokenizer(texts, context_length=self.model.context_length).to(self.device)
                output = self.model(tokens) if self.text_only else self.model.encode_text(tokens)
            else:
                inputs = self.processor(text=texts, padding="max_length", truncation=True, return_tensors="pt").to(self.device)
                output = self.model(**inputs).pooler_output if self.text_only else self.model.get_text_features(**inputs)
            if not self.torch.is_tensor(output):
                output = output.pooler_output
            return output.float().cpu().numpy()

    def encode_images(self, paths):
        from PIL import Image
        vectors = []
        with self.torch.inference_mode():
            for path in paths:
                with Image.open(path) as image:
                    image = image.convert("RGB")
                    if self.method == "pe-core":
                        inputs = self.preprocess(image).unsqueeze(0).to(self.device)
                        output = self.model.encode_image(inputs)
                    else:
                        inputs = self.processor(images=image, return_tensors="pt").to(self.device)
                        output = self.model.get_image_features(**inputs)
                if not self.torch.is_tensor(output):
                    output = output.pooler_output
                vectors.append(output.float().cpu().numpy()[0])
        return np.asarray(vectors, dtype=np.float32)
