"""Freeze text-retrieval evaluation inputs, run five API methods, and export evidence."""
import argparse
import csv
import hashlib
import html
import json
from pathlib import Path
import platform
import statistics
import time
from datetime import datetime, timezone
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parent.parent
METHODS = ('pe-core', 'siglip2', 'bm25', 'bge-m3', 'fusion')
NAMES = {'pe-core': 'PE-Core bigG', 'siglip2': 'SigLIP 2 Giant', 'bm25': 'BM25 + BLIP',
         'bge-m3': 'BGE-M3 + BLIP', 'fusion': 'BGE-M3 + BM25 RRF'}


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read_csv(path):
    with Path(path).open(encoding='utf-8-sig', newline='') as file:
        return list(csv.DictReader(file))


def write_json(path, value):
    path = Path(path)
    temp = path.with_suffix(path.suffix + '.tmp')
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    temp.replace(path)


def write_csv(path, fields, rows):
    with Path(path).open('w', encoding='utf-8-sig', newline='') as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def load_inputs(root):
    queries = read_csv(root / 'data/validation_queries.csv')
    corpus = [row['image_id'] for row in read_csv(root / 'data/sources.csv') if row['split'] == 'db']
    if len(corpus) != 50 or len(set(corpus)) != 50:
        raise ValueError('Expected 50 unique database images')
    if len(queries) != 10 or len({row['query_id'] for row in queries}) != 10:
        raise ValueError('Expected 10 unique validation queries')
    truths = {}
    for name, filename in [('text', 'text_ground_truth.csv'), ('legacy_pose', 'ground_truth.csv')]:
        rows = read_csv(root / 'data' / filename)
        truth = {row['query_id']: row['relevant_ids'].split(';') for row in rows}
        if len(rows) != len(truth) or set(truth) != {q['query_id'] for q in queries}:
            raise ValueError(f'{name}: query IDs differ')
        for qid, ids in truth.items():
            if not ids or len(ids) != len(set(ids)) or not set(ids) <= set(corpus):
                raise ValueError(f'{name}: invalid relevant IDs for {qid}')
        truths[name] = truth
    return queries, corpus, truths


def metrics(ranked, relevant):
    if not relevant or len(ranked) != len(set(ranked)):
        raise ValueError('Empty relevance or duplicate ranked IDs')
    relevant = set(relevant)
    positions = [i + 1 for i, image_id in enumerate(ranked) if image_id in relevant]
    hits = sum(image_id in relevant for image_id in ranked[:5])
    return {'hit_at_1': int(bool(positions) and positions[0] == 1),
            'hit_at_5': int(bool(positions) and positions[0] <= 5),
            'precision_at_5': hits / 5, 'recall_at_5': hits / len(relevant),
            'mrr_at_50': 1 / positions[0] if positions else 0,
            'first_relevant_rank': positions[0] if positions else None,
            'hits_at_5': hits, 'relevant_count': len(relevant)}


def freeze(root, output):
    queries, corpus, truths = load_inputs(root)
    files = ['data/validation_queries.csv', 'data/text_ground_truth.csv', 'data/text_relevance_audit.csv',
             'data/ground_truth.csv', 'data/sources.csv', 'data/captions.csv',
             'data/indexes/pe-core.npz', 'data/indexes/siglip2.npz']
    files += [f'data/raw_images/db/{image_id}.jpg' for image_id in corpus]
    files += ['backend/search.py', 'backend/models.py', 'backend/main.py', 'scripts/benchmark.py']
    protocol = {'frozen_at_utc': datetime.now(timezone.utc).isoformat(), 'methods': list(METHODS),
                'queries': queries, 'corpus_ids': corpus, 'truths': truths,
                'sha256': {name: digest(root / name) for name in files},
                'annotation': 'Automated visual labels for fixed text queries, without independent human verification. Existing queries were previously benchmarked. No claim of unseen test or original preregistration.',
                'ranking': 'Exact search over 50 database images. Top 5 retained for report; all 50 retained for MRR. Deterministic image-ID tie break.',
                'latency': 'One explicit warm-up query per method, recorded separately; 10 sequential measured requests, no repetitions. Shared CPU server; not a controlled hardware speed comparison.',
                'fusion': 'Equal-weight reciprocal rank fusion of BGE-M3 and BM25, k=60, lexical ranks only for positive BM25 scores. No tuning on reviewed labels.'}
    output.mkdir(parents=True, exist_ok=True)
    if (output / 'protocol.json').exists():
        raise FileExistsError('Protocol already frozen; use a new --output directory for a new evaluation')
    write_json(output / 'protocol.json', protocol)
    print(f'Frozen 10 queries, 50 images, two relevance definitions and five methods: {output / "protocol.json"}')


def request_json(base, path, payload=None):
    data = None if payload is None else json.dumps(payload).encode()
    req = Request(base.rstrip('/') + path, data=data, headers={'Content-Type': 'application/json'})
    with urlopen(req, timeout=240) as response:
        return json.load(response)


def run(root, output, base):
    protocol_path = output / 'protocol.json'
    protocol = json.loads(protocol_path.read_text(encoding='utf-8'))
    for name, expected in protocol['sha256'].items():
        if digest(root / name) != expected:
            raise ValueError(f'Frozen input changed: {name}')
    health = request_json(base, '/api/health')
    if health['corpus_size'] != 50:
        raise ValueError('API corpus size differs')
    report = {'started_at_utc': datetime.now(timezone.utc).isoformat(), 'protocol_sha256': digest(protocol_path),
              'environment': {'runner_python': platform.python_version(), 'runner_platform': platform.platform(),
                              'api_base': base, 'api_health_before': health}, 'methods': {}}
    for method in METHODS:
        warm_start = time.perf_counter()
        request_json(base, '/api/search', {'query': protocol['queries'][0]['query'], 'method': method, 'limit': 5})
        warmup = time.perf_counter() - warm_start
        rows = []
        for query in protocol['queries']:
            start = time.perf_counter()
            response = request_json(base, '/api/search', {'query': query['query'], 'method': method, 'limit': 50})
            seconds = time.perf_counter() - start
            ranked = response['results']
            ids = [row['image_id'] for row in ranked]
            if response['method'] != method or len(ids) != 50 or set(ids) != set(protocol['corpus_ids']):
                raise ValueError(f'Incomplete or unexpected API ranking: {method}/{query["query_id"]}')
            rows.append({**query, 'seconds': seconds, 'ranking': ranked,
                         'metrics': {name: metrics(ids, truth[query['query_id']]) for name, truth in protocol['truths'].items()}})
        summary = {}
        for label in protocol['truths']:
            summary[label] = {key: statistics.mean(row['metrics'][label][key] for row in rows)
                              for key in ('hit_at_1', 'hit_at_5', 'precision_at_5', 'recall_at_5', 'mrr_at_50')}
        report['methods'][method] = {'warmup_seconds': warmup, 'median_seconds': statistics.median(r['seconds'] for r in rows),
                                     'summary': summary, 'queries': rows}
        write_json(output / 'benchmark.partial.json', report)
        print(f'{method}: Hit@5={sum(r["metrics"]["text"]["hit_at_5"] for r in rows)}/10, median={report["methods"][method]["median_seconds"]:.3f}s', flush=True)
    report['finished_at_utc'] = datetime.now(timezone.utc).isoformat()
    report['environment']['api_health_after'] = request_json(base, '/api/health')
    write_json(output / 'benchmark.json', report)
    (output / 'benchmark.partial.json').unlink()
    render(output)


def render(output):
    protocol_path = output / 'protocol.json'
    protocol = json.loads(protocol_path.read_text(encoding='utf-8'))
    report = json.loads((output / 'benchmark.json').read_text(encoding='utf-8'))
    if digest(protocol_path) != report['protocol_sha256'] or set(report['methods']) != set(METHODS):
        raise ValueError('Incomplete benchmark or changed protocol')
    summaries, details, top5 = [], [], []
    for method in METHODS:
        value = report['methods'][method]
        for label in protocol['truths']:
            summaries.append({'method': method, 'relevance': label, **value['summary'][label],
                              'warmup_seconds': value['warmup_seconds'], 'median_seconds': value['median_seconds']})
        for row in value['queries']:
            qid = row['query_id']
            details.append({'query_id': qid, 'query': row['query'], 'method': method,
                            'relevant_ids': ';'.join(protocol['truths']['text'][qid]), **row['metrics']['text'], 'seconds': row['seconds']})
            for rank, item in enumerate(row['ranking'][:5], 1):
                top5.append({'query_id': qid, 'method': method, 'rank': rank, 'image_id': item['image_id'],
                             'relevant': int(item['image_id'] in protocol['truths']['text'][qid]),
                             'semantic_score': item['semantic_score'], 'bm25_score': item['bm25_score'], 'rrf_score': item['rrf_score']})
    write_csv(output / 'summary.csv', list(summaries[0]), summaries)
    write_csv(output / 'per_query.csv', list(details[0]), details)
    write_csv(output / 'top5.csv', list(top5[0]), top5)
    comparison = []
    for i, query in enumerate(protocol['queries']):
        qid = query['query_id']
        comparison.append({**query, 'relevant_ids': ';'.join(protocol['truths']['text'][qid]),
                           **{m: ';'.join(r['image_id'] for r in report['methods'][m]['queries'][i]['ranking'][:5]) for m in METHODS}})
    write_csv(output / 'comparison_5_methods.csv', list(comparison[0]), comparison)
    md = ['# Benchmark ASUNA-text', '', '10 fixed English queries, 50 database images. Relevance uses automated visual labels frozen before this run, without independent human verification. The queries were used in an earlier evaluation.', '',
          '| Metric | ' + ' | '.join(NAMES[m] for m in METHODS) + ' |', '|---|' + '---:|' * 5]
    for label, key in [('Hit@5', 'hit_at_5'), ('Top-1', 'hit_at_1'), ('Precision@5', 'precision_at_5'), ('Recall@5', 'recall_at_5'), ('MRR@50', 'mrr_at_50')]:
        values = [report['methods'][m]['summary']['text'][key] for m in METHODS]
        cells = [f'{round(v * 10)}/10' if key in ('hit_at_5', 'hit_at_1') else f'{v:.3f}' for v in values]
        md.append('| ' + label + ' | ' + ' | '.join(cells) + ' |')
    for label, key in [('Warm-up API (s)', 'warmup_seconds'), ('Median measured API (s)', 'median_seconds')]:
        md.append('| ' + label + ' | ' + ' | '.join(f'{report["methods"][m][key]:.3f}' for m in METHODS) + ' |')
    md += ['', 'Hit@5 counts queries with any relevant top-5 image. Precision@5 averages correct/5; Recall@5 averages correct/number of relevant images. MRR uses all 50 ranks. Timings are observed on a shared CPU server; warm-up includes any model switching/loading and is separate from measured queries.', '',
           '## Per-query top 5', '', 'A star marks an image relevant to the literal text review.', '',
           '| Query | ' + ' | '.join(NAMES[m] for m in METHODS) + ' |', '|---|' + '---|' * 5]
    for i, query in enumerate(protocol['queries']):
        qid = query['query_id']; relevant = set(protocol['truths']['text'][qid])
        cells = []
        for m in METHODS:
            cells.append(', '.join(item['image_id'] + ('*' if item['image_id'] in relevant else '') for item in report['methods'][m]['queries'][i]['ranking'][:5]))
        md.append('| ' + qid + ' | ' + ' | '.join(cells) + ' |')
    md += ['', '## Legacy pose-label comparison', '', 'Same rankings scored against the original inherited ASUNA pose labels; do not confuse these scores with the text-reviewed labels.', '',
           '| Metric | ' + ' | '.join(NAMES[m] for m in METHODS) + ' |', '|---|' + '---:|' * 5]
    for label, key in [('Hit@5', 'hit_at_5'), ('MRR@50', 'mrr_at_50')]:
        md.append('| ' + label + ' | ' + ' | '.join(f'{report["methods"][m]["summary"]["legacy_pose"][key]:.3f}' for m in METHODS) + ' |')
    md += ['', '## Files', '', '- `protocol.json`: frozen queries, labels and SHA-256 of corpus, captions, indexes and serving code.', '- `benchmark.json`: all 50 ranks and scores for every query/method, runtime and API health.', '- `comparison_5_methods.csv`: query, relevant IDs, and five method columns.', '- `top5.csv`, `per_query.csv`, `summary.csv`: presentation and spreadsheet tables.', '- `report.html`: local image gallery; green borders mean reviewed relevance, not model confidence.', '']
    (output / 'results.md').write_text('\n'.join(md), encoding='utf-8')
    parts = ['<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>ASUNA-text benchmark</title>',
             '<style>body{font:15px system-ui;margin:24px;max-width:1500px}section{margin:40px 0}table{border-collapse:collapse;width:100%}td,th{padding:8px;border:1px solid #aaa}figure{display:inline-block;margin:4px;width:180px;vertical-align:top}img{width:176px;height:110px;object-fit:contain;border:2px solid #aaa}.relevant{border:3px solid green}figcaption{font-size:12px}h3{margin-bottom:4px}</style>',
             '<h1>ASUNA-text: five-method evidence gallery</h1><p>10 queries / 50 database images. Green marks a match under the automated relevance labels. The labels lack independent human verification; the queries are not a new test set.</p>']
    for i, q in enumerate(protocol['queries']):
        qid = q['query_id']; relevant = set(protocol['truths']['text'][qid])
        parts.append(f'<section><h2>{html.escape(qid)}: {html.escape(q["query"])}</h2><p>Relevant: {html.escape(", ".join(sorted(relevant)))}</p>')
        for method in METHODS:
            row = report['methods'][method]['queries'][i]
            parts.append(f'<h3>{html.escape(NAMES[method])} — first relevant rank {row["metrics"]["text"]["first_relevant_rank"]}</h3><div>')
            for rank, item in enumerate(row['ranking'][:5], 1):
                image_id = item['image_id']; cls = 'relevant' if image_id in relevant else ''
                parts.append(f'<figure><img class="{cls}" src="../data/raw_images/db/{html.escape(image_id)}.jpg" alt="{html.escape(image_id)}"><figcaption>#{rank} {html.escape(image_id)}</figcaption></figure>')
            parts.append('</div>')
        parts.append('</section>')
    parts.append('</html>')
    (output / 'report.html').write_text('\n'.join(parts), encoding='utf-8')
    print(f'Exported evidence tables and gallery to {output}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('freeze', 'run', 'render'))
    parser.add_argument('--root', type=Path, default=ROOT)
    parser.add_argument('--output', type=Path, default=ROOT / 'results')
    parser.add_argument('--base-url', default='http://127.0.0.1:8000')
    args = parser.parse_args()
    if args.action == 'freeze':
        freeze(args.root, args.output)
    elif args.action == 'run':
        run(args.root, args.output, args.base_url)
    else:
        render(args.output)


if __name__ == '__main__':
    main()
