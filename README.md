# Bird Classification on Apple Silicon

**PARK, SEHO** · University image-classification competition · PyTorch / MPS

Classify 200 bird species with fine-tuned ConvNeXtV2-Base and Swin-Base models.
A confidence gate uses ConvNeXtV2 alone for confident cases and combines both
models for uncertain cases, with six deterministic test-time views.

**Recorded public result: Macro F1 0.9079, fifth among 18 displayed entries.**

[Notion portfolio](https://www.notion.so/41235ef6f53181fd9255cb766f46b9d8) ·
[Dataset and trained models](https://github.com/PSH020408/Bird-Classification-MPS/releases/tag/v1.0.0) ·
[Results and analysis](docs/RESULTS.md)

## How it was built: problem → idea → result → feedback

**Idea → design → build → feedback → revise.** The rows below are the points where a result pushed me to change the approach.

| Problem I saw | Idea and approach | What the result showed | What I changed next |
| --- | --- | --- | --- |
| A single fine-tuned model stopped improving the public score | Combine two different backbones (ConvNeXtV2 + Swin) with an equal average | Macro F1 0.9052 | Tried to improve the combination itself |
| Weighting the stronger model more (0.55 : 0.45) should have helped | Tested it instead of assuming | 0.9032, lower than the equal average | Dropped fixed weights; use model B only when model A is unsure (confidence ≤ 0.75): 0.9065 |
| Predictions still changed with crop and scale | Average six test-time views (TTA) on the final pipeline | **0.9079**, fifth of 18 displayed entries | Recorded that the TTA mechanism was not isolated; listed the missing ablations |
| The notebook result depended on Colab mounts and cell order | Rebuilt it as a local MPS package with hashes, checkpoints and tests | 1,400 / 1,400 archived predictions reproduced | Separated the historical score from what the new code proves |

Intermediate scores are historical report records, not new reruns. Details: [docs/RESULTS.md](docs/RESULTS.md)

## Reproduce the archived predictions

The dataset and original trained weights are available as release assets; Git
history contains source and metadata. Total downloads are approximately 1.72 GB:
10,388 course images plus two model files. Upstream non-commercial
research/education conditions and attribution are documented in
[dataset notes](docs/DATASET.md) and [third-party notices](docs/THIRD_PARTY.md).

```bash
git clone https://github.com/PSH020408/Bird-Classification-MPS.git
cd Bird-Classification-MPS
uv venv --python 3.13 .venv
uv pip install --python .venv/bin/python -r requirements-lock.txt
uv pip install --python .venv/bin/python -e .
source .venv/bin/activate

bird-download --asset all --destination data
bird-data-audit --dataset data/dataset --verify evidence/dataset-manifest.json
bird-predict --device mps --images data/dataset/val \
  --weights-a data/models/best_model_A_final.pth \
  --weights-b data/models/best_model_B_final.pth \
  --class-map evidence/class-map.json \
  --compare-submission evidence/historical-submission.csv \
  --output runs/replay
```

Python 3.13 is the verified environment. Without uv, create/activate a Python 3.13
virtual environment and use `python -m pip install -r requirements-lock.txt`,
then `python -m pip install -e .`. Use `--device cpu` when MPS is unavailable.
Use `--limit 4` for a quick inference check; it writes JSON instead of a partial
competition submission.

## Results

| Measurement | Result | Meaning |
| --- | --- | --- |
| Saved public leaderboard | Macro F1 **0.9079**, rank **5/18** | Historical server-scored course result |
| Full Mac replay | **1,400/1,400 predictions match** | New inference using original weights matches the archived CSV |
| CSV file | SHA-256 identical | Byte-for-byte reproduction, including ordered IDs |
| Model B gate | **161/1,400 images** | B was evaluated for 11.5% of images |
| Replay loop on this Mac | **98.08 s**, approximately **14.27 images/s** | One measured run; includes loading/transforming images, excludes model initialization/download |

The replay uses a MacBook Pro M4 Pro, 24 GB unified memory, MPS, float32,
batch size 4 and TTA chunk size 8. Timings are observations from one run, not a
guarantee or a speedup comparison. Matching an archived CSV is distinct from
recomputing F1 against hidden ground-truth labels.

## Pipeline

```mermaid
flowchart LR
    I[Bird image] --> T[Six TTA views]
    T --> A[ConvNeXtV2 probabilities]
    A --> G{Maximum probability > 0.75?}
    G -->|Yes| P[Predicted class]
    G -->|No| B[Swin probabilities]
    B --> E[Equal average with A]
    E --> P
```

Model A: `convnextv2_base.fcmae_ft_in22k_in1k`.
Model B: `swin_base_patch4_window7_224.ms_in22k_ft_in1k`.
Both retain pretrained feature extractors and use 200-class heads. The maintained
code keeps the submitted TTA geometry as `legacy` mode; `zoom` is an optional
unscored alternative with actual changes to crop coverage.

## Train locally

```bash
bird-train --device mps --train-dir data/dataset/train \
  --backbone convnext --output runs/model-a
bird-train --device mps --train-dir data/dataset/train \
  --backbone swin --output runs/model-b

# Continue an epoch-boundary checkpoint with the same configuration.
bird-train --device mps --train-dir data/dataset/train \
  --backbone swin --output runs/model-b --resume runs/model-b/last.pt
```

The 90:10 stratified internal split has 8,089 training and 899 holdout images,
separate from 1,400 server-scored validation images. Training uses Mixup/CutMix,
soft-target cross entropy, AdamW, warmup/cosine scheduling and clipped gradients.
Defaults are 70 epochs, batch size 8 and workers 0. Model-only release weights
support inference; complete newly generated `last.pt` files also restore optimizer,
scheduler, class map, configuration, data fingerprint and RNG state.

The maintained implementation changes parts of the training setup from the
submitted notebook. It does not assign the historical F1 to a newly retrained run.

## Code and checks

| Module | Responsibility |
| --- | --- |
| `data.py` | Class IDs, internal split, content fingerprint and TTA |
| `train.py` | Fine-tuning, internal Macro F1 and complete recovery state |
| `predict.py` | Batched/chunked conditional inference, CSV validation and historical comparison |
| `artifacts.py` | Verified release downloads and staged dataset extraction |
| `data_audit.py` | Image manifest, byte hashes and duplicate detection |
| `runtime.py` | Local device/seed setup, environment records and atomic checkpoint saves |

```bash
pytest -q
ruff check src tests
```

Thirteen tests cover gating, TTA, class maps, complete CSVs, dataset fingerprints,
recovery state, artifact hashes/extraction and prediction comparisons. Full-size
Mac training checks also verified updates of both backbones and a Swin state
restoration followed by another update. See [validation](evidence/validation.json)
and [implementation details](docs/METHOD.md).

Basic CNN/RNN/LSTM coursework remains in Notion. This repository focuses on the
competition, its implementation, downloadable artifacts and recorded results.
