import csv
import re
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, StrictInt, StrictStr, field_validator

from .search import PreparationError, SearchIndex, load_documents

ROOT = Path(__file__).resolve().parent.parent


class SearchRequest(BaseModel):
    query: StrictStr = Field(min_length=1, max_length=1000)
    limit: StrictInt = Field(default=10, ge=1, le=50)
    method: Literal["pe-core", "siglip2", "bge-m3", "bm25", "fusion"] = "fusion"

    @field_validator("query")
    @classmethod
    def nonblank_query(cls, value):
        if not value.strip():
            raise ValueError("Query must not be blank")
        return value


class IndexedSearchRequest(BaseModel):
    query_id: StrictStr
    limit: StrictInt = Field(default=10, ge=1, le=50)
    method: Literal["pe-core", "siglip2", "bge-m3", "bm25", "fusion"] = "fusion"


def create_app(index=None, image_dir=None, frontend_dir=None, metadata_path=None, query_dir=None):
    image_dir = Path(image_dir) if image_dir is not None else ROOT / "data" / "raw_images" / "db"
    frontend_dir = Path(frontend_dir) if frontend_dir is not None else ROOT / "frontend"
    metadata_path = Path(metadata_path) if metadata_path is not None else ROOT / "data" / "sources.csv"
    query_dir = Path(query_dir) if query_dir is not None else image_dir.parent / "query"
    if index is None:
        index = SearchIndex(load_documents(metadata_path, image_dir), image_dir,
                            ROOT / "data" / "captions.csv", ROOT / "data" / "indexes")
    allowed_images = {row["image_id"] for row in index.documents}
    app = FastAPI()
    app.state.index = index

    @app.get("/api/health")
    def health():
        return {"status": "ok", "corpus_size": len(index.documents), "ready": index.ready,
                "models": index.readiness(), "bm25_available": index.bm25_available()}

    @app.get("/api/queries")
    def queries():
        with (ROOT / "data" / "validation_queries.csv").open(encoding="utf-8-sig", newline="") as source:
            return {"queries": list(csv.DictReader(source))}

    @app.post("/api/search")
    def search(request: SearchRequest):
        try:
            results = index.search(request.query, request.limit, request.method)
        except PreparationError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        return {"query": request.query, "method": request.method, "results": results}

    @app.post("/api/search/indexed")
    def search_indexed(request: IndexedSearchRequest):
        with (ROOT / "data" / "validation_queries.csv").open(encoding="utf-8-sig", newline="") as source:
            query = next((row["query"] for row in csv.DictReader(source)
                          if row["query_id"] == request.query_id), None)
        if query is None:
            raise HTTPException(status_code=404, detail="Unknown query ID")
        try:
            results = index.search_indexed(query, request.limit, request.method)
        except PreparationError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        return {"query": query, "method": request.method, "results": results}

    def dataset_items():
        with metadata_path.open(encoding="utf-8-sig", newline="") as source:
            rows = csv.DictReader(source)
            return [
                {"image_id": row["image_id"], "split": row["split"],
                 "pose_id": row["pose_id"], "pose_name": row["pose_name"],
                 "image_url": f"/images/{row['split']}/{row['image_id']}.jpg"}
                for row in rows
                if row["split"] in {"db", "query"}
                and re.fullmatch(r"[A-Za-z0-9_-]+", row["image_id"])
            ]

    @app.get("/api/dataset")
    def dataset():
        return {"items": dataset_items()}

    def serve_image(directory, image_name):
        path = (directory / image_name).resolve()
        if path.parent != directory.resolve() or not path.is_file():
            raise HTTPException(status_code=404, detail="Image not found")
        return FileResponse(path, media_type="image/jpeg")

    @app.get("/images/db/{image_name}")
    def image(image_name: str):
        if not image_name.endswith(".jpg") or image_name[:-4] not in allowed_images:
            raise HTTPException(status_code=404, detail="Image not found")
        return serve_image(image_dir, image_name)

    @app.get("/images/query/{image_name}")
    def query_image(image_name: str):
        if (not image_name.endswith(".jpg") or
                not re.fullmatch(r"[A-Za-z0-9_-]+", image_name[:-4]) or
                not any(item["split"] == "query" and item["image_id"] == image_name[:-4]
                        for item in dataset_items())):
            raise HTTPException(status_code=404, detail="Image not found")
        return serve_image(query_dir, image_name)

    @app.get("/")
    def home():
        return FileResponse(frontend_dir / "index.html")

    app.mount("/static", StaticFiles(directory=frontend_dir, check_dir=False), name="static")
    return app


app = create_app()
