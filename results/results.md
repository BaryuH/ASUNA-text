# Benchmark ASUNA-text

10 fixed English queries, 50 database images. Relevance uses automated visual labels frozen before this run, without independent human verification. The queries were used in an earlier evaluation.

| Metric | PE-Core bigG | SigLIP 2 Giant | BM25 + BLIP | BGE-M3 + BLIP | BGE-M3 + BM25 RRF |
|---|---:|---:|---:|---:|---:|
| Hit@5 | 8/10 | 3/10 | 7/10 | 7/10 | 7/10 |
| Top-1 | 6/10 | 0/10 | 1/10 | 1/10 | 2/10 |
| Precision@5 | 0.420 | 0.080 | 0.160 | 0.140 | 0.180 |
| Recall@5 | 0.468 | 0.077 | 0.213 | 0.151 | 0.217 |
| MRR@50 | 0.708 | 0.169 | 0.369 | 0.337 | 0.411 |
| Warm-up API (s) | 113.524 | 35.226 | 0.060 | 29.630 | 0.752 |
| Median measured API (s) | 3.426 | 0.875 | 0.046 | 0.801 | 0.719 |

Hit@5 counts queries with any relevant top-5 image. Precision@5 averages correct/5; Recall@5 averages correct/number of relevant images. MRR uses all 50 ranks. Timings are observed on a shared CPU server; warm-up includes any model switching/loading and is separate from measured queries.

## Per-query top 5

A star marks an image relevant to the literal text review.

| Query | PE-Core bigG | SigLIP 2 Giant | BM25 + BLIP | BGE-M3 + BLIP | BGE-M3 + BM25 RRF |
|---|---|---|---|---|---|
| Q01 | P01_04*, P01_02, P09_02, P01_03, P02_01 | P08_01, P07_01, P01_05, P03_05, P07_05 | P09_03, P01_01*, P10_03, P08_01, P08_02 | P06_02, P05_02, P02_03, P09_03, P02_05 | P09_03, P08_02, P02_01, P05_02, P08_01 |
| Q02 | P01_02, P01_04, P09_02, P02_01*, P02_02 | P08_01, P07_01, P10_05, P02_04, P01_05 | P08_01, P09_03, P01_01, P10_03, P02_01* | P06_02, P02_03*, P05_02, P09_03, P10_05 | P09_03, P08_01, P02_01*, P10_03, P02_03* |
| Q03 | P10_04, P10_03, P05_02, P10_01, P05_03 | P07_01, P08_01, P07_05, P08_02, P10_02 | P05_02, P10_03, P09_03, P01_01, P10_05 | P10_05, P05_02, P10_03, P06_02, P06_03 | P05_02, P10_03, P10_05, P09_03, P06_03 |
| Q04 | P04_04*, P08_01, P10_04, P03_01, P04_05* | P07_01, P01_05, P08_01, P03_05*, P05_04 | P09_03, P08_02, P05_05, P07_02, P09_01 | P05_02, P06_02, P02_03, P06_03, P03_04* | P09_03, P08_02, P05_02, P10_05, P06_03 |
| Q05 | P05_03*, P05_02*, P08_01, P08_02, P08_03 | P07_01, P08_01, P01_05, P07_05, P08_05 | P09_03, P05_01*, P01_01, P10_05, P05_05* | P02_03, P05_02*, P09_03, P06_02, P04_04 | P09_03, P05_02*, P08_02, P06_05, P06_03 |
| Q06 | P05_02, P06_02*, P04_05, P06_04*, P03_04 | P07_01, P08_01, P07_05, P02_05, P01_05 | P09_03, P05_02, P10_03, P01_01, P02_01 | P05_02, P09_03, P02_03, P06_03*, P07_01 | P05_02, P09_03, P10_03, P06_03*, P06_05* |
| Q07 | P07_03*, P07_05*, P07_02*, P07_01*, P08_05 | P08_01, P07_01*, P07_05*, P05_04, P01_05 | P09_03, P07_01*, P01_01, P08_05, P10_05 | P06_02, P02_03, P05_02, P07_01*, P04_04 | P07_01*, P09_03, P08_05, P05_02, P10_05 |
| Q08 | P08_05*, P08_02*, P08_01*, P07_02, P08_04* | P07_01, P05_04, P08_01*, P06_02, P10_02 | P09_03, P05_02, P10_03, P08_01*, P01_01 | P05_02, P07_01, P08_05*, P02_03, P09_03 | P05_02, P09_03, P10_03, P10_05, P08_01* |
| Q09 | P07_03, P08_04, P08_05, P08_02, P09_01 | P07_01, P08_01, P01_05, P10_05, P05_04 | P09_03*, P08_01, P01_01, P08_02, P02_01 | P10_05, P07_01, P02_03, P06_02, P05_02 | P09_03*, P10_05, P08_01, P02_01, P08_02 |
| Q10 | P10_03*, P10_01*, P10_04*, P10_02*, P10_05* | P07_01, P05_04, P04_03, P02_05, P03_05 | P05_02, P09_03, P10_03*, P01_01, P08_02 | P10_05*, P02_03, P06_02, P05_02, P06_03 | P05_02, P10_05*, P08_02, P02_01, P06_05 |

## Legacy pose-label comparison

Same rankings scored against the original inherited ASUNA pose labels; do not confuse these scores with the text-reviewed labels.

| Metric | PE-Core bigG | SigLIP 2 Giant | BM25 + BLIP | BGE-M3 + BLIP | BGE-M3 + BM25 RRF |
|---|---:|---:|---:|---:|---:|
| Hit@5 | 0.900 | 0.400 | 0.700 | 0.600 | 0.700 |
| MRR@50 | 0.706 | 0.197 | 0.360 | 0.325 | 0.407 |

## Files

- `protocol.json`: frozen queries, labels and SHA-256 of corpus, captions, indexes and serving code.
- `benchmark.json`: all 50 ranks and scores for every query/method, runtime and API health.
- `comparison_5_methods.csv`: query, relevant IDs, and five method columns.
- `top5.csv`, `per_query.csv`, `summary.csv`: presentation and spreadsheet tables.
- `report.html`: local image gallery; green borders mean reviewed relevance, not model confidence.
