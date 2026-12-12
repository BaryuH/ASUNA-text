"""Build one reusable image index, downloading its model if necessary."""
import argparse
from pathlib import Path

from .search import build_image_index, load_documents


def main():
    root = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, choices=("pe-core", "siglip2"))
    parser.add_argument("--sources", type=Path, default=root / "data" / "sources.csv")
    parser.add_argument("--image-dir", type=Path, default=root / "data" / "raw_images" / "db")
    parser.add_argument("--index-dir", type=Path, default=root / "data" / "indexes")
    args = parser.parse_args()
    documents = load_documents(args.sources, args.image_dir)
    build_image_index(documents, args.image_dir, args.index_dir, args.model)
    print(f"Indexed {len(documents)} images for {args.model} in {args.index_dir}")


if __name__ == "__main__":
    main()
