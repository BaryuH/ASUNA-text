from io import BytesIO

import httpx
from fastapi.testclient import TestClient
from PIL import Image

from scripts.local_fe import create_app


def test_media_is_local_even_when_upstream_is_unavailable(tmp_path, monkeypatch):
    images = tmp_path / 'images'
    credentials = tmp_path / 'relay.auth'
    credentials.write_text('test-user:test-password', encoding='utf-8')
    data = BytesIO()
    Image.new('RGB', (3, 2), 'green').save(data, 'JPEG')
    for split, name in [('db', 'P01_01.jpg'), ('query', 'Q01.jpg')]:
        (images / split).mkdir(parents=True)
        (images / split / name).write_bytes(data.getvalue())

    async def unavailable(*args, **kwargs):
        raise AssertionError('Media must never request the upstream API')

    monkeypatch.setattr(httpx.AsyncClient, 'request', unavailable)
    app = create_app('https://unavailable.example', 8020, credentials, images)
    with TestClient(app, base_url='http://127.0.0.1:8020') as client:
        for path in ['/images/db/P01_01.jpg', '/images/query/Q01.jpg']:
            response = client.get(path)
            assert response.status_code == 200
            assert response.headers['content-type'] == 'image/jpeg'
            assert response.content == data.getvalue()
            assert client.get(path, headers={'If-None-Match': response.headers['etag']}).status_code == 304
            assert client.head(path).status_code == 200
        assert client.get('/images/db/missing.jpg').status_code == 404
        assert client.get('/images/%2e%2e/relay.auth').status_code == 404
        assert client.get('/').status_code == 200
        queries = client.get('/api/queries')
        assert queries.status_code == 200
        assert [row['query_id'] for row in queries.json()['queries']] == [f'Q{i:02}' for i in range(1, 11)]
        assert 'inverted V' in queries.json()['queries'][4]['query']
