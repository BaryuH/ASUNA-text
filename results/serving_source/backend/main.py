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


def create_app(index=None, image_dir=None, frontend_dir=None):
    image_dir = Path(image_dir) if image_dir is not None else ROOT / "data" / "raw_images" / "db"
    frontend_dir = Path(frontend_dir) if frontend_dir is not None else ROOT / "frontend"
    if index is None:
        index = SearchIndex(load_documents(ROOT / "data" / "sources.csv", image_dir), image_dir,
                            ROOT / "data" / "captions.csv", ROOT / "data" / "indexes")
    allowed_images = {row["image_id"] for row in index.documents}
    app = FastAPI()
    app.state.index = index

    @app.get("/api/health")
    def health():
        return {"status": "ok", "corpus_size": len(index.documents), "ready": index.ready,
                "models": index.readiness(), "bm25_available": index.bm25_available()}

    @app.post("/api/search")
    def search(request: SearchRequest):
        try:
            results = index.search(request.query, request.limit, request.method)
        except PreparationError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        return {"query": request.query, "method": request.method, "results": results}

    @app.get("/images/db/{image_name}")
    def image(image_name: str):
        if not image_name.endswith(".jpg") or image_name[:-4] not in allowed_images:
            raise HTTPException(status_code=404, detail="Image not found")
        path = image_dir / image_name
        if not path.is_file():
            raise HTTPException(status_code=404, detail="Image not found")
        return FileResponse(path, media_type="image/jpeg")

    @app.get("/")
    def home():
        return FileResponse(frontend_dir / "index.html")

    app.mount("/static", StaticFiles(directory=frontend_dir, check_dir=False), name="static")
    return app


app = create_app()
