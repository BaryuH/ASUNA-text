"""Serve local frontend/media files and relay only API calls to one fixed HTTPS upstream."""
import argparse
import csv
from contextlib import asynccontextmanager
from pathlib import Path
from urllib.parse import urlsplit

import httpx
import uvicorn
from fastapi import FastAPI, HTTPException, Request, Response
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from starlette.middleware.trustedhost import TrustedHostMiddleware

ROOT = Path(__file__).resolve().parents[1]
FRONTEND = ROOT / 'frontend'
ROUTES = {'POST': {'search/image', 'search/indexed', 'search/text', 'api/search', 'api/search/indexed'},
          'GET': {'health', 'dataset', 'api/health', 'api/dataset'}}


def create_app(upstream, port, credentials, image_root=None):
    parsed = urlsplit(upstream)
    if (parsed.scheme != 'https' or not parsed.hostname or parsed.username or parsed.password
            or parsed.path not in ('', '/') or parsed.query or parsed.fragment):
        raise ValueError('Expected a fixed HTTPS endpoint origin')
    user, separator, password = credentials.read_text(encoding='utf-8').strip().partition(':')
    if not separator or not user or not password:
        raise ValueError('Expected user:password in local relay credential file')

    @asynccontextmanager
    async def lifespan(app):
        async with httpx.AsyncClient(base_url=upstream.rstrip('/'), timeout=httpx.Timeout(240, connect=10),
                                     auth=(user, password), headers={'ngrok-skip-browser-warning': '1'}) as app.state.upstream:
            yield

    app = FastAPI(lifespan=lifespan, docs_url=None, redoc_url=None, openapi_url=None)
    origins = {f'http://{host}:{p}' for host in ('localhost', '127.0.0.1') for p in (port, 3000)}
    app.add_middleware(CORSMiddleware, allow_origins=sorted(origins), allow_methods=['GET', 'POST'],
                       allow_headers=['Content-Type'])
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=['localhost', '127.0.0.1'])
    app.mount('/static', StaticFiles(directory=FRONTEND), name='static')
    app.mount('/images', StaticFiles(directory=image_root or ROOT / 'data' / 'raw_images'), name='images')

    @app.get('/')
    def index():
        return FileResponse(FRONTEND / 'index.html')

    @app.get('/api/queries')
    def queries():
        with (ROOT / 'data' / 'validation_queries.csv').open(encoding='utf-8-sig', newline='') as source:
            return {'queries': list(csv.DictReader(source))}

    @app.api_route('/{path:path}', methods=['GET', 'POST'])
    async def relay(path: str, request: Request):
        if request.headers.get('origin') not in origins | {None}:
            raise HTTPException(403, 'Unknown local frontend origin')
        if path not in ROUTES[request.method]:
            raise HTTPException(404)
        body = bytearray()
        async for chunk in request.stream():
            if len(body) + len(chunk) > 11 * 1024 * 1024:
                raise HTTPException(413, 'Upload too large')
            body.extend(chunk)
        headers = {'Content-Type': request.headers['content-type']} if 'content-type' in request.headers else {}
        try:
            result = await request.app.state.upstream.request(request.method, '/' + path,
                                                              headers=headers, content=bytes(body))
        except httpx.TimeoutException as exc:
            raise HTTPException(504, 'Backend timed out') from exc
        except httpx.RequestError as exc:
            raise HTTPException(502, 'Cannot reach the configured tunnel') from exc
        return Response(result.content, status_code=result.status_code,
                        headers={'Content-Type': result.headers.get('content-type', 'application/octet-stream')})

    return app


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--upstream', required=True)
    parser.add_argument('--port', type=int, default=8020)
    parser.add_argument('--auth-file', type=Path, default=Path.home() / '.config/asuna/relay.auth')
    parser.add_argument('--image-root', type=Path, help='Local dataset root containing db/ and query/')
    args = parser.parse_args()
    uvicorn.run(create_app(args.upstream, args.port, args.auth_file, args.image_root), host='127.0.0.1', port=args.port)
