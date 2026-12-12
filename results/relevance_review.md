# Text relevance review

These labels are a single AI-assisted visual annotation review, not human annotations. The reviewer examined all 50 corpus images in labeled contact sheets and reopened difficult images at full resolution, comparing each image against every one of the 10 unchanged English queries. The reviewer did not consult previous benchmark results or rankings, and did not use generated model captions as visual evidence. A visible pose, rather than a filename's pose group, determines each judgment. The audit contains all 500 query/image pairs, a binary relevance decision, an ambiguity flag, and a short visual rationale. The relevant IDs in `data/text_ground_truth.csv` are the positive audit decisions, separated by semicolons.

Judgments are conservative where a query's necessary relation cannot be seen: such a pair is generally negative and flagged ambiguous, rather than credited based on a presumed pose. Ambiguity may also accompany a positive when the main relation is visible but a secondary detail is obscured or imperfect. Examples include the cropped rear leg in P01_02, the foreshortened limbs in P02_04 and P09_01, the hidden feet in P08_03, and the cropped standing foot in P07_05. Clothing, overlaps, camera angle, crops, and image resolution limit certainty; these are not independently adjudicated labels.

Descriptions can overlap across original pose groups. In particular, Q03 does not require bent elbows and Q04 does not require raised thighs, so visually matching chest-up backbends from both P03 and P04 can be relevant to either query. Q04 excludes the visibly bent-arm P03_01 and P03_02. Q08 requires a vertically aligned two-foot stance; merely having both feet down in a staggered lunge is not sufficient. Q09 requires the leg spread to be visually supported, not inferred from the pose name.

| Query | Relevant | Ambiguous pairs |
| --- | ---: | ---: |
| Q01 | 2 | 3 |
| Q02 | 3 | 2 |
| Q03 | 10 | 1 |
| Q04 | 8 | 1 |
| Q05 | 5 | 0 |
| Q06 | 5 | 1 |
| Q07 | 5 | 1 |
| Q08 | 4 | 1 |
| Q09 | 4 | 1 |
| Q10 | 5 | 0 |

The labels were written before the new comparison runs and should remain frozen for them. This image/query set has previously been benchmarked, so it is not an unseen test set; the blind review does not make it one. No claim is made that the labels or protocol were preregistered in the original session. Contact sheets under `results/vis/` are local review artifacts containing source images and should not be published as public data without appropriate rights.
