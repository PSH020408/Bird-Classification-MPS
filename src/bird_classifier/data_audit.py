"""Verify the course dataset, class IDs and image bytes. PARK, SEHO."""

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

from .runtime import file_hash, write_json


def audit(directory):
    """Record bytes/hashes and class IDs; validation images have no known label."""
    directory = Path(directory)
    records, duplicates, counts = [], defaultdict(list), Counter()
    for split in ("train", "val"):
        for path in sorted((directory / split).rglob("*.jpg")):
            relative = path.relative_to(directory).as_posix()
            label = int(path.parent.name.split("_", 1)[0]) if split == "train" else None
            row = {
                "path": relative,
                "split": split,
                "class_id": label,
                "bytes": path.stat().st_size,
                "sha256": file_hash(path),
            }
            records.append(row)
            duplicates[row["sha256"]].append(relative)
            counts[split] += 1
    if not records:
        raise ValueError("No images found; point --dataset at the directory with train/ and val/")
    return {
        "author": "PARK, SEHO",
        "counts": dict(counts),
        "images": records,
        "duplicate_groups": [v for v in duplicates.values() if len(v) > 1],
        "policy": "Preserve competition image IDs even when image bytes are identical.",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, type=Path)
    parser.add_argument("--output", type=Path, default=Path("runs/data-audit.json"))
    parser.add_argument("--verify", type=Path, help="Compare with a previously recorded manifest")
    args = parser.parse_args()
    report = audit(args.dataset)
    if args.verify:
        expected = json.loads(args.verify.read_text())
        if expected["images"] != report["images"]:
            raise ValueError("Dataset files differ from the recorded manifest")
        report["verification"] = "all image paths, bytes, labels and SHA-256 values match"
    write_json(args.output, report)
    print(
        {
            "counts": report["counts"],
            "duplicate_groups": report["duplicate_groups"],
            "verification": report.get("verification", "manifest written"),
        }
    )


if __name__ == "__main__":
    main()
