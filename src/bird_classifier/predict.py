"""Batched confidence-gated TTA and submission validation. PARK, SEHO."""

import argparse
import csv
import json
import time
from pathlib import Path

import timm
import torch
from torch.utils.data import DataLoader

from .data import MODEL_NAMES, BirdPredictionDataset, TTATransform, validate_class_map
from .runtime import environment, file_hash, positive_int, runtime_args, setup, write_json


def load_model(path, model_name, device):
    """Load original or maintained state dictionaries on CPU before moving to MPS."""
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if "model" in checkpoint:
        if checkpoint.get("model_name", model_name) != model_name:
            raise ValueError("Checkpoint backbone does not match the requested model")
        if "class_to_idx" in checkpoint:
            validate_class_map(checkpoint["class_to_idx"])
        state = checkpoint["model"]
    else:
        state = checkpoint  # Original state_dict-only .pth files remain supported.
    model = timm.create_model(model_name, pretrained=False, num_classes=200)
    model.load_state_dict(state, strict=True)
    del checkpoint, state
    return model.to(device).eval()


@torch.inference_mode()
def tta_probabilities(model, views, chunk_size=8):
    """[B,T,C,H,W] -> [B*T,C,H,W] -> mean probabilities [B,200]."""
    if chunk_size < 1:
        raise ValueError("chunk_size must be positive")
    batch, transforms = views.shape[:2]
    flattened = views.flatten(0, 1)
    probabilities = [model(x).softmax(-1) for x in flattened.split(chunk_size)]
    return torch.cat(probabilities).reshape(batch, transforms, -1).mean(1)


@torch.inference_mode()
def conditional_predict(model_a, model_b, views, threshold=0.75, chunk_size=8):
    """Gate individual images after averaging A's TTA views; skip B for confident A cases."""
    if not 0 <= threshold <= 1:
        raise ValueError("Confidence threshold must be in [0, 1]")
    probs_a = tta_probabilities(model_a, views, chunk_size)
    # Original submission uses strictly > 0.75 for A-only decisions.
    uncertain = probs_a.max(1).values <= threshold
    predictions = probs_a.argmax(1)
    selected = uncertain.nonzero(as_tuple=True)[0]
    if selected.numel():
        probs_b = tta_probabilities(model_b, views.index_select(0, selected), chunk_size)
        predictions[selected] = ((probs_a[selected] + probs_b) / 2).argmax(1)
    return predictions, selected.numel()


def write_submission(path, rows, expected_count=1400):
    """Validate the complete ordered ID contract before writing any output file."""
    expected_ids = [f"{i:04d}" for i in range(expected_count)]
    if [row[0] for row in rows] != expected_ids:
        raise ValueError("Submission must contain exactly the expected image IDs in order")
    if any(not isinstance(c, int) or not 0 <= c < 200 for _, c in rows):
        raise ValueError("class_id must be an integer in [0, 199]")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["image_id", "class_id"])
        writer.writerows(rows)


def compare_predictions(rows, reference):
    """Compare archived class predictions; agreement is not ground-truth Macro F1."""
    with Path(reference).open(newline="", encoding="utf-8") as stream:
        records = list(csv.DictReader(stream))
    expected = {row["image_id"]: int(row["class_id"]) for row in records}
    if len(expected) != len(records):
        raise ValueError("Reference CSV contains duplicate image IDs")
    if any(image_id not in expected for image_id, _ in rows):
        raise ValueError("Reference CSV is missing predicted image IDs")
    differences = [
        {"image_id": image_id, "historical_class": expected[image_id], "predicted_class": label}
        for image_id, label in rows
        if expected[image_id] != label
    ]
    return {
        "compared_images": len(rows),
        "reference_images": len(expected),
        "matching_predictions": len(rows) - len(differences),
        "agreement": (len(rows) - len(differences)) / len(rows) if rows else None,
        "differences": differences,
        "reference_sha256": file_hash(reference),
        "interpretation": "agreement with archived predictions; not ground-truth F1",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    runtime_args(parser, "runs/prediction")
    parser.add_argument("--images", type=Path, required=True)
    parser.add_argument("--weights-a", type=Path, required=True)
    parser.add_argument("--weights-b", type=Path, required=True)
    parser.add_argument("--class-map", type=Path)
    parser.add_argument("--batch-size", type=positive_int, default=4)
    parser.add_argument("--tta-chunk-size", type=positive_int, default=8)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--threshold", type=float, default=0.75)
    parser.add_argument("--tta-mode", choices=["legacy", "zoom"], default="legacy")
    parser.add_argument("--limit", type=positive_int, help="Smoke test only; writes no submission")
    parser.add_argument(
        "--compare-submission",
        type=Path,
        help="Compare predictions with an archived submission CSV",
    )
    args = parser.parse_args()
    if args.workers < 0 or not 0 <= args.threshold <= 1:
        parser.error("workers must be nonnegative and threshold must be in [0, 1]")
    device = setup(args.device, args.seed)
    if args.class_map:
        validate_class_map(json.loads(args.class_map.read_text()))
    dataset = BirdPredictionDataset(args.images, TTATransform(mode=args.tta_mode))
    if args.limit:
        dataset = torch.utils.data.Subset(dataset, range(min(args.limit, len(dataset))))
    loader = DataLoader(dataset, args.batch_size, num_workers=args.workers)
    model_a = load_model(args.weights_a, MODEL_NAMES["convnext"], device)
    model_b = load_model(args.weights_b, MODEL_NAMES["swin"], device)
    results, gated = [], 0
    started = time.perf_counter()
    for ids, views in loader:
        predictions, count = conditional_predict(
            model_a, model_b, views.to(device), args.threshold, args.tta_chunk_size
        )
        results.extend(zip(ids, predictions.cpu().tolist()))
        gated += count
        if len(results) % 100 == 0 or len(results) == len(dataset):
            print(f"Predicted {len(results)}/{len(dataset)} images", flush=True)
    if device.type == "mps":
        torch.mps.synchronize()
    elif device.type == "cuda":
        torch.cuda.synchronize()
    elapsed = time.perf_counter() - started
    report = {
        "author": "PARK, SEHO",
        "environment": environment(device),
        "samples": len(results),
        "tta_mode": args.tta_mode,
        "threshold": args.threshold,
        "batch_size": args.batch_size,
        "tta_chunk_size": args.tta_chunk_size,
        "workers": args.workers,
        "seed": args.seed,
        "images_using_model_b": gated,
        "smoke_test_only": bool(args.limit),
        "inference_seconds": elapsed,
        "images_per_second": len(results) / elapsed,
        "weights_sha256": {"A": file_hash(args.weights_a), "B": file_hash(args.weights_b)},
        "predictions": results if args.limit else None,
    }
    if args.compare_submission:
        report["historical_comparison"] = compare_predictions(results, args.compare_submission)
    if args.limit:
        write_json(args.output / "smoke-predictions.json", report)
    else:
        write_submission(args.output / "submission.csv", results)
        report["submission_sha256"] = file_hash(args.output / "submission.csv")
        write_json(args.output / "inference.json", report)


if __name__ == "__main__":
    main()
