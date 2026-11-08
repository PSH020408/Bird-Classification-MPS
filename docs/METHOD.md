# Implementation and design decisions

**PARK, SEHO**

## Data flow

`ImageFolder` sorts three-digit class folders. `validate_class_map()` checks that
folder prefixes and numerical class IDs agree, avoiding silent label permutations.
Training and holdout use separate dataset objects so the holdout never receives
training augmentation. The seed-42 stratified indices and a hash over actual
training-image bytes are saved with recovery state.

The public-validation loader preserves IDs 0000–1399. It opens each image once,
converts grayscale images to RGB and returns six normalized views. Two public
IDs contain identical bytes; both IDs are required and are preserved.

## Training

Mixup/CutMix create soft class targets, so training uses SoftTargetCrossEntropy.
Internal evaluation uses ordinary hard-label cross entropy and averages F1 across
all 200 species. AdamW updates use gradient clipping, a five-epoch warmup and
cosine decay. MPS float32 is the portable local baseline; backend errors are not
hidden behind a blanket fallback or disabled memory protections.

`best.pt` retains the selected inference model; `last.pt` retains the most recent
epoch boundary with model, optimizer, scheduler, epoch, history, best score,
configuration, class map, data content fingerprint and all relevant RNG states.
The exact configuration and data must match when resuming.

## Conditional inference

The input tensor has shape [batch, views, channels, height, width]. A bounded
chunk processes the flattened batch/view dimension. Softmax is applied to each
view before averaging, preserving the original probability-averaging rule.

If A's maximum average probability is strictly above 0.75, use A's argmax.
At or below 0.75, use the argmax of the equal average of A and B. The gate selects
individual images within a batch rather than forcing the entire batch through B.
Both models remain loaded: the gate saves B forward work, not its resident
weight memory. No measured speedup relative to an always-B baseline is claimed.

## TTA geometry

The historical transform changes both resize and crop dimensions, so their ratio
stays nearly constant. `legacy` mode reproduces those dimensions and yielded the
same complete archived CSV in the new Mac replay. Its different scales mainly
change resampling/interpolation rather than the intended large crop-area changes.

`zoom` keeps resize at 256 and changes center-crop size before resizing to 224.
It is a distinct optional experiment without an established leaderboard score.
The report's bird-part preservation explanation is a hypothesis, not an
experimentally isolated causal result.

## Local efficiency and robustness

- Mac MPS selection is explicit and recorded; model/input tensors use the same device.
- Workers default to zero; entry points have main guards and worker callbacks are
  module-level for optional macOS spawning.
- Checkpoints load on CPU before the model moves to MPS, limiting transient device copies.
- Each image is decoded once, TTA work is chunked and B is called only for gated images.
- CSV checks reject partial, reordered or out-of-range results before writing.
- Release downloads use streamed temporary files and validate size/SHA-256.
  Dataset extraction rejects escaping paths and symlinks and verifies image hashes
  before installing a new directory.

These are maintained implementation choices. Batch size and scheduler details
differ from the original training notebook, while original checkpoint inference
remains supported.
