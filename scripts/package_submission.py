"""Package source, report evidence and the 50 database images; never package credentials or model caches."""
import argparse
import hashlib
import json
from pathlib import Path
import zipfile

ROOT = Path(__file__).resolve().parent.parent


def package(root, destination):
    required = ['README.md', 'reproduce.md', 'requirements.txt', 'LICENSE', 'results/benchmark.json', 'results/protocol.json',
                'results/results.md', 'results/report.html', 'results/report_vi.md',
                'results/comparison_5_methods.csv', 'results/top5.csv', 'results/summary.csv', 'results/per_query.csv', 'results/demo_live.json',
                'results/relevance_review.md', 'results/environment.json', 'data/sources.csv', 'data/frames_plan.csv',
                'data/validation_queries.csv', 'data/text_ground_truth.csv', 'data/text_relevance_audit.csv',
                'data/ground_truth.csv', 'data/captions.csv', 'data/README.md', 'data/collect_frames.py',
                'data/indexes/pe-core.npz', 'data/indexes/siglip2.npz',
                'data/indexes/queries-pe-core.npz', 'data/indexes/queries-siglip2.npz', 'data/indexes/queries-bge-m3.npz']
    for folder, pattern in [('backend', '*.py'), ('frontend', '*'), ('scripts', '*.py'), ('tests', '*.py'), ('kaggle', '*.py')]:
        required += [str(p.relative_to(root)).replace('\\', '/') for p in sorted((root / folder).glob(pattern)) if p.is_file()]
    images = sorted((root / 'data/raw_images/db').glob('*.jpg'))
    if len(images) != 50:
        raise ValueError(f'Expected 50 database JPEGs, found {len(images)}')
    required += [str(p.relative_to(root)).replace('\\', '/') for p in images]
    required += [str(p.relative_to(root)).replace('\\', '/') for p in sorted((root / 'results/vis').glob('*.jpg'))]
    required += [str(p.relative_to(root)).replace('\\', '/') for p in sorted((root / 'data/raw_images/query').glob('*.jpg'))]
    required += [str(p.relative_to(root)).replace('\\', '/') for p in sorted((root / 'results/serving_source').rglob('*.py'))]
    demo_script = 'results/demo_5_minutes.md'
    if (root / demo_script).is_file():
        required.append(demo_script)
    required = sorted(set(required))
    for name in required:
        if not (root / name).is_file():
            raise FileNotFoundError(name)
    protocol = json.loads((root / 'results/protocol.json').read_text(encoding='utf-8'))
    for name, expected in protocol['sha256'].items():
        actual = hashlib.sha256((root / name).read_bytes()).hexdigest()
        if actual != expected:
            snapshot = root / 'results/serving_source' / name
            if not name.endswith('.py') or not snapshot.is_file() or hashlib.sha256(snapshot.read_bytes()).hexdigest() != expected:
                raise ValueError(f'Frozen benchmark input changed: {name}')
    report = json.loads((root / 'results/benchmark.json').read_text(encoding='utf-8'))
    if report['protocol_sha256'] != hashlib.sha256((root / 'results/protocol.json').read_bytes()).hexdigest():
        raise ValueError('Protocol does not match benchmark')
    manifest = {name: hashlib.sha256((root / name).read_bytes()).hexdigest() for name in required}
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix('.zip.tmp')
    with zipfile.ZipFile(temporary, 'w', compression=zipfile.ZIP_DEFLATED) as archive:
        for name in required:
            archive.write(root / name, 'ASUNA-text/' + name)
        archive.writestr('ASUNA-text/SUBMISSION_MANIFEST.json', json.dumps(manifest, indent=2) + '\n')
    with zipfile.ZipFile(temporary) as archive:
        corrupt = archive.testzip()
        if corrupt:
            raise ValueError(f'Corrupt ZIP entry: {corrupt}')
        for name, expected in manifest.items():
            if hashlib.sha256(archive.read('ASUNA-text/' + name)).hexdigest() != expected:
                raise ValueError(f'ZIP checksum mismatch: {name}')
    temporary.replace(destination)
    print(f'Packaged and verified {len(required)} files, 50 corpus images: {destination} ({destination.stat().st_size:,} bytes)')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=ROOT)
    parser.add_argument('--output', type=Path, default=ROOT.parent / 'ASUNA-text-submission.zip')
    args = parser.parse_args()
    package(args.root, args.output)


if __name__ == '__main__':
    main()
