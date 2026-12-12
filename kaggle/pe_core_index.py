"""Build ASUNA-text's PE-Core image index on a Kaggle GPU.

Attach the private dataset containing backend/ and data/raw_images/db/.
Only the resulting index is saved as kernel output.
"""
import os
from pathlib import Path
import subprocess
import sys

workspaces = [
    path.parent.parent for path in Path("/kaggle/input").rglob("sources.csv")
    if (path.parent.parent / "backend" / "search.py").is_file()
    and (path.parent / "raw_images" / "db").is_dir()
]
if len(workspaces) != 1:
    raise RuntimeError(f"Expected one attached ASUNA-text dataset, found {len(workspaces)}")
workspace = workspaces[0]

subprocess.run([sys.executable, "-m", "pip", "install", "-q", "open_clip_torch>=3.0,<4", "timm>=1.0.15"], check=True)
import torch
if not torch.cuda.is_available():
    raise RuntimeError("A CUDA GPU is required; enable a GPU accelerator for the Kaggle run")
print(f"CUDA device: {torch.cuda.get_device_name(0)}", flush=True)
os.environ["RETRIEVAL_DEVICE"] = "cuda"
os.environ["HF_HUB_DISABLE_XET"] = "1"
sys.path.insert(0, str(workspace))
from backend.search import build_image_index, image_hashes, load_documents, load_image_index

image_dir = workspace / "data" / "raw_images" / "db"
documents = load_documents(workspace / "data" / "sources.csv", image_dir)
if len(documents) != 50:
    raise RuntimeError(f"Expected 50 database images, found {len(documents)}")
output = Path("/kaggle/working")
build_image_index(documents, image_dir, output, "pe-core")
embeddings = load_image_index(documents, image_hashes(documents, image_dir), output, "pe-core")
print(f"Validated PE-Core index: {embeddings.shape}", flush=True)
