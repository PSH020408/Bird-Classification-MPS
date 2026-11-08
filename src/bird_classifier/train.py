"""Train one competition backbone locally, with full epoch-boundary recovery. PARK, SEHO."""

import argparse
import math

import timm
import torch
from sklearn.metrics import f1_score
from timm.data import Mixup
from timm.loss import SoftTargetCrossEntropy
from torch import nn
from torch.utils.data import DataLoader

from .data import MODEL_NAMES, data_fingerprint, split_datasets
from .runtime import (
    capture_rng,
    environment,
    positive_float,
    positive_int,
    restore_rng,
    runtime_args,
    save_checkpoint,
    seed_worker,
    setup,
    write_json,
)


def lr_factor(epoch, total, warmup=5):
    """Linear warmup then cosine decay; return a multiplier for the backbone's base LR."""
    if epoch < warmup:
        return 0.02 + 0.98 * epoch / warmup
    progress = (epoch - warmup) / max(1, total - warmup)
    return 0.1 + 0.9 * (1 + math.cos(math.pi * min(progress, 1))) / 2


def train_epoch(model, loader, optimizer, mixup, device):
    """Train with soft labels from Mixup/CutMix, clipping gradients before the update."""
    model.train()
    loss_fn = SoftTargetCrossEntropy()
    total_loss, count = 0.0, 0
    for x, labels in loader:
        x, labels = x.to(device), labels.to(device)
        x, soft_targets = mixup(x, labels)
        optimizer.zero_grad(set_to_none=True)
        # FP32 is the portable Mac baseline; do not suppress arbitrary backend exceptions.
        loss = loss_fn(model(x), soft_targets)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        optimizer.step()
        total_loss += loss.item() * len(labels)
        count += len(labels)
    if not count:
        raise ValueError("No complete training batch; reduce --batch-size")
    return total_loss / count


@torch.inference_mode()
def evaluate(model, loader, device):
    """Use hard labels, no gradients, and equal weighting across all 200 species."""
    model.eval()
    predictions, labels = [], []
    total_loss, count = 0.0, 0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        logits = model(x)
        total_loss += nn.functional.cross_entropy(logits, y, reduction="sum").item()
        count += len(y)
        predictions.extend(logits.argmax(1).cpu().tolist())
        labels.extend(y.cpu().tolist())
    return {
        "loss": total_loss / count,
        "macro_f1": f1_score(
            labels, predictions, labels=list(range(200)), average="macro", zero_division=0
        ),
        "samples": count,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    runtime_args(parser, "runs/birds")
    parser.add_argument("--train-dir", required=True)
    parser.add_argument("--backbone", choices=list(MODEL_NAMES), required=True)
    parser.add_argument("--epochs", type=positive_int, default=70)
    parser.add_argument("--batch-size", type=positive_int, default=8)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--val-fraction", type=float, default=0.1)
    parser.add_argument("--lr", type=positive_float)
    parser.add_argument("--resume", type=str, help="A full last.pt checkpoint, not legacy weights")
    args = parser.parse_args()
    if args.batch_size % 2 or args.workers < 0 or not 0 < args.val_fraction < 1:
        parser.error("Mixup needs an even batch size; workers >= 0; 0 < val-fraction < 1")
    device = setup(args.device, args.seed)
    train, val = split_datasets(args.train_dir, args.val_fraction, args.seed)
    class_map = train.dataset.class_to_idx
    generator = torch.Generator().manual_seed(args.seed)
    # Workers=0 is robust in macOS terminals and notebooks. Opt into spawned workers explicitly.
    options = {
        "num_workers": args.workers,
        "pin_memory": device.type == "cuda",
        "worker_init_fn": seed_worker,
    }
    train_loader = DataLoader(
        train, args.batch_size, shuffle=True, drop_last=True, generator=generator, **options
    )
    val_loader = DataLoader(val, args.batch_size, **options)
    config = {
        "backbone": args.backbone,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "workers": args.workers,
        "seed": args.seed,
        "val_fraction": args.val_fraction,
        "lr": args.lr if args.lr is not None else (5e-5 if args.backbone == "convnext" else 3.5e-5),
        "train_indices": train.indices,
        "validation_indices": val.indices,
        "training_data_sha256": data_fingerprint(train.dataset),
    }
    model = timm.create_model(
        MODEL_NAMES[args.backbone],
        pretrained=not bool(args.resume),
        num_classes=200,
        drop_path_rate=0.3 if args.backbone == "convnext" else 0.2,
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config["lr"], weight_decay=0.01)
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda epoch: lr_factor(epoch, args.epochs)
    )
    best_f1, start, history = -1.0, 0, []
    if args.resume:
        # A weights-only historical file is insufficient: Adam moments and schedule matter.
        checkpoint = torch.load(args.resume, map_location="cpu", weights_only=True)
        if checkpoint.get("kind") != "bird_training" or checkpoint.get("config") != config:
            raise ValueError(
                "Resume requires a matching full training checkpoint and configuration"
            )
        if checkpoint["class_to_idx"] != class_map:
            raise ValueError("Class mapping changed since the checkpoint")
        model.load_state_dict(checkpoint["model"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        scheduler.load_state_dict(checkpoint["scheduler"])
        best_f1, start = checkpoint["best_f1"], checkpoint["epoch"]
        history = checkpoint["history"]
        restore_rng(checkpoint["rng"], generator)
    mixup = Mixup(
        mixup_alpha=0.8,
        cutmix_alpha=1.0,
        prob=0.7,
        switch_prob=0.5,
        mode="batch",
        label_smoothing=0.05,
        num_classes=200,
    )
    write_json(args.output / "class-map.json", class_map)
    write_json(args.output / "config.json", {**config, "environment": environment(device)})
    for epoch in range(start, args.epochs):
        loss = train_epoch(model, train_loader, optimizer, mixup, device)
        validation = evaluate(model, val_loader, device)
        row = {
            "epoch": epoch + 1,
            "lr": optimizer.param_groups[0]["lr"],
            "train_loss": loss,
            **validation,
        }
        history.append(row)
        print(row, flush=True)
        improved = validation["macro_f1"] > best_f1
        best_f1 = max(best_f1, validation["macro_f1"])
        scheduler.step()
        if improved:
            # best.pt is the selected inference model; last.pt below is recovery state.
            save_checkpoint(
                args.output / "best.pt",
                {
                    "model": model.state_dict(),
                    "model_name": MODEL_NAMES[args.backbone],
                    "class_to_idx": class_map,
                    "epoch": epoch + 1,
                    "macro_f1": best_f1,
                },
            )
        save_checkpoint(
            args.output / "last.pt",
            {
                "kind": "bird_training",
                "model_name": MODEL_NAMES[args.backbone],
                "format_version": 1,
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict(),
                "epoch": epoch + 1,
                "best_f1": best_f1,
                "class_to_idx": class_map,
                "config": config,
                "history": history,
                "rng": capture_rng(generator),
            },
        )
        write_json(
            args.output / "metrics.json",
            {
                "author": "PARK, SEHO",
                "evaluation": "stratified internal holdout, not the competition leaderboard",
                "best_macro_f1": best_f1,
                "history": history,
            },
        )


if __name__ == "__main__":
    main()
