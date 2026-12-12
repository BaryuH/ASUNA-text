import json

import torch
from open_clip.model import _build_text_tower
from safetensors.torch import save_file
from transformers import SiglipConfig, SiglipModel, SiglipTextModel

from backend.models import load_pe_text_tower


def test_pe_text_tower_matches_checkpoint(tmp_path):
    config = {"embed_dim": 8, "text_cfg": {"context_length": 4, "vocab_size": 16,
                                             "width": 8, "heads": 2, "layers": 1},
              "custom_text": True}
    reference = _build_text_tower(config["embed_dim"], config["text_cfg"]).eval()
    (tmp_path / "open_clip_config.json").write_text(json.dumps({"model_cfg": config}), encoding="utf-8")
    weights = {"text." + name: value.contiguous() for name, value in reference.state_dict().items()}
    weights["visual.unused"] = torch.ones(1)
    save_file(weights, tmp_path / "open_clip_model.safetensors")
    actual = load_pe_text_tower(tmp_path).eval()
    tokens = torch.tensor([[1, 2, 3, 4]])
    with torch.inference_mode():
        torch.testing.assert_close(actual(tokens), reference(tokens))


def test_siglip_text_tower_matches_full_model(tmp_path):
    config = SiglipConfig(
        text_config={"vocab_size": 32, "hidden_size": 16, "intermediate_size": 32,
                     "num_hidden_layers": 1, "num_attention_heads": 4, "max_position_embeddings": 8},
        vision_config={"hidden_size": 16, "intermediate_size": 32, "num_hidden_layers": 1,
                       "num_attention_heads": 4, "image_size": 8, "patch_size": 4},
    )
    full = SiglipModel(config).eval()
    full.save_pretrained(tmp_path, safe_serialization=True)
    text, info = SiglipTextModel.from_pretrained(
        tmp_path, config=config.text_config, local_files_only=True, output_loading_info=True)
    text.eval()
    assert not info["missing_keys"] and not info["mismatched_keys"]
    inputs = {"input_ids": torch.tensor([[1, 2, 3, 4, 0, 0, 0, 0]]),
              "attention_mask": torch.tensor([[1, 1, 1, 1, 0, 0, 0, 0]])}
    with torch.inference_mode():
        torch.testing.assert_close(text(**inputs).pooler_output, full.get_text_features(**inputs))
