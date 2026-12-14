# Conveyor belt images and updated annotations

The published splits contain 2,345 JPEG files at 640 × 640 resolution and one YOLO text file per image. Each nonempty line holds a zero-based class ID and the normalized center x, center y, width and height of one box. Use the original filenames to match labels.

| Split | Images | 0 block | 1 crack | 2 foreign | 3 hole | Total boxes |
|---|---:|---:|---:|---:|---:|---:|
| train | 1876 | 8271 | 361 | 1983 | 335 | 10950 |
| val | 234 | 1219 | 43 | 247 | 48 | 1557 |
| test | 235 | 1181 | 44 | 225 | 30 | 1480 |
| Total | 2345 | 10671 | 448 | 2455 | 413 | 13987 |

The image collection was previously described in [Xie et al., Mining 2026](https://doi.org/10.3390/mining6010008). These updated annotations contain 13,987 boxes. Scores based on earlier annotations cannot be compared directly.

## Split integrity

The original split files are preserved in [belt.yaml](belt.yaml). The 2,345 files have 2,335 distinct SHA-256 image digests. Six training images repeat earlier training files. Two validation images and two test images are byte-identical to training images. See [overlap.csv](overlap.csv) for the exact pairs. Treat scores on the original split as potentially affected by overlap.

From the repository root, run `python verify_data.py`. This checks all files against [SHA256SUMS](SHA256SUMS), verifies box counts and ranges, and generates the optional lists for [filtered.yaml](filtered.yaml). Pass `--filtered` to the training and evaluation commands for an additional check with 232 validation and 233 test images. The training split is unchanged. This check only removes byte-identical cross-split images. Some filename prefixes before `.rf.` recur across splits, so this check cannot establish independence by source frame, sequence or site. For new generalization studies, use verified source groups or independently acquired data.

## Reuse

The software notices in this repository concern code. No separate reuse license for the images or annotations is granted here. Contact the repository owner for reuse terms.
