# v1.0.0 — competition source, dataset and trained models

**PARK, SEHO**

This release contains the 200-species bird classification implementation and the
exact course artifacts used for local inference.

- `course-birds-dataset.zip`: 8,988 training images, 1,400 public-validation images,
  dataset notice and image manifest. ZIP SHA-256 is recorded in `SHA256SUMS`.
- `best_model_A_final.pth`: fine-tuned ConvNeXtV2-Base, 200 classes.
- `best_model_B_final.pth`: fine-tuned Swin-Base, 200 classes.
- `SHA256SUMS`, dataset/model source notices and the upstream Swin MIT notice.

Run `bird-download --asset all` from the installed source package to verify and
install these files. Normal Git history contains source and metadata rather than
the approximately 1.72 GB binary artifacts.

The saved public leaderboard result is Macro F1 0.9079, rank 5 among 18 displayed
entries. A full M4 Pro MPS inference run reproduced all 1,400 archived predictions
and the exact CSV SHA-256. It used model B on 161 images and took 98.08 seconds in
one observed run. Prediction agreement is distinct from a new ground-truth F1
evaluation; public-validation labels are not supplied.

Use these photographs/checkpoints for non-commercial research and education,
retaining the original source notices. Dataset photographs and source pretrained
models remain attributable to their original authors. See `DATASET.md`,
`THIRD_PARTY.md`, the Swin MIT notice and the linked ConvNeXtV2 CC BY-NC 4.0 terms.
