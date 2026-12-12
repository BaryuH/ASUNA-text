import csv

import httpx
import pytest
from fastapi.testclient import TestClient

from backend.main import ROOT, create_app
from backend.search import PreparationError
from scripts.local_fe import create_app as create_relay


class RecordingIndex:
    documents = []

    def __init__(self):
        self.calls = []
        self.failure = None

    def search_indexed(self, query, limit, method):
        self.calls.append((query, limit, method))
        if self.failure:
            raise PreparationError(self.failure)
        return [{"image_id": "example"}]

    def search(self, query, limit, method):
        self.calls.append((query, limit, method))
        return []


def canonical_queries():
    with (ROOT / 'data' / 'validation_queries.csv').open(encoding='utf-8-sig', newline='') as source:
        return list(csv.DictReader(source))


@pytest.mark.parametrize('method', ['pe-core', 'siglip2', 'bge-m3', 'bm25', 'fusion'])
def test_indexed_search_resolves_canonical_text(tmp_path, method):
    index = RecordingIndex()
    client = TestClient(create_app(index, tmp_path, tmp_path))
    for row in canonical_queries():
        response = client.post('/api/search/indexed', json={'query_id': row['query_id'], 'method': method, 'limit': 3})
        assert response.status_code == 200
        assert response.json() == {'query': row['query'], 'method': method, 'results': [{'image_id': 'example'}]}
        assert index.calls[-1] == (row['query'], 3, method)


def test_indexed_search_rejects_unknown_and_invalid_requests(tmp_path):
    index = RecordingIndex()
    client = TestClient(create_app(index, tmp_path, tmp_path))
    for query_id in ['Q00', 'Q11', 'q01', 'Q1', '']:
        assert client.post('/api/search/indexed', json={'query_id': query_id}).status_code == 404
    for body in [{}, {'query_id': 1}, {'query_id': 'Q01', 'limit': 0},
                 {'query_id': 'Q01', 'method': 'invalid'}]:
        assert client.post('/api/search/indexed', json=body).status_code == 422
    assert not index.calls
    index.failure = 'Not prepared'
    assert client.post('/api/search/indexed', json={'query_id': 'Q01'}).status_code == 503
    response = client.post('/api/search', json={'query': 'arbitrary text', 'method': 'bm25'})
    assert response.json() == {'query': 'arbitrary text', 'method': 'bm25', 'results': []}
    assert index.calls[-1] == ('arbitrary text', 10, 'bm25')


def test_relay_forwards_indexed_search(tmp_path, monkeypatch):
    credentials = tmp_path / 'relay.auth'
    credentials.write_text('user:password', encoding='utf-8')
    images = tmp_path / 'images'
    images.mkdir()
    calls = []

    async def request(self, method, path, **kwargs):
        calls.append((method, path, kwargs))
        return httpx.Response(200, json={'query': 'canonical', 'method': 'bm25', 'results': []})

    monkeypatch.setattr(httpx.AsyncClient, 'request', request)
    with TestClient(create_relay('https://example.com', 8020, credentials, images),
                    base_url='http://127.0.0.1:8020') as client:
        response = client.post('/api/search/indexed', json={'query_id': 'Q01', 'method': 'bm25'})
        assert response.status_code == 200
        assert response.json()['query'] == 'canonical'
        assert calls[0][0:2] == ('POST', '/api/search/indexed')
        assert b'Q01' in calls[0][2]['content']
        assert len(client.get('/api/queries').json()['queries']) == 10
