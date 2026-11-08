"""Download the released course dataset and trained weights. PARK, SEHO."""

import argparse
import importlib.resources
import json
import os
import shutil
import stat
import tempfile
import urllib.request
import zipfile
from pathlib import Path, PurePosixPath

from .runtime import file_hash


def download_file(url, destination, expected_sha256, expected_bytes):
    """Stream to a temporary file and publish it only after size and SHA-256 checks."""
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        if (
            destination.stat().st_size == expected_bytes
            and file_hash(destination) == expected_sha256
        ):
            return destination
        raise ValueError(f"Existing file differs from the release: {destination}")
    temporary = destination.with_suffix(destination.suffix + ".part")
    request = urllib.request.Request(url, headers={"User-Agent": "bird-classification-mps/1.0"})
    try:
        with (
            urllib.request.urlopen(request, timeout=120) as response,
            temporary.open("wb") as output,
        ):
            shutil.copyfileobj(response, output, length=1024 * 1024)
        if temporary.stat().st_size != expected_bytes or file_hash(temporary) != expected_sha256:
            raise ValueError("Downloaded artifact failed its size or SHA-256 check")
        os.replace(temporary, destination)
    finally:
        temporary.unlink(missing_ok=True)
    return destination


def verify_extracted(directory, manifest):
    """Check every expected image without inventing labels for public-validation images."""
    for entry in manifest["images"]:
        path = Path(directory) / entry["path"]
        if not path.is_file() or path.stat().st_size != entry["bytes"]:
            raise ValueError(f"Missing or wrong-size dataset image: {entry['path']}")
        if file_hash(path) != entry["sha256"]:
            raise ValueError(f"Dataset image content differs: {entry['path']}")


def extract_dataset(archive, destination):
    """Reject escaping paths/symlinks; stage extraction before installing the dataset."""
    destination = Path(destination)
    destination.mkdir(parents=True, exist_ok=True)
    target = destination / "dataset"
    with zipfile.ZipFile(archive) as source:
        for member in source.infolist():
            path = PurePosixPath(member.filename)
            if (
                path.is_absolute()
                or ".." in path.parts
                or "\\" in member.filename
                or not path.parts
                or path.parts[0] != "dataset"
                or stat.S_ISLNK(member.external_attr >> 16)
            ):
                raise ValueError(f"Unsafe dataset archive entry: {member.filename}")
        manifest = json.loads(source.read("dataset/DATASET_MANIFEST.json"))
        if target.exists():
            # Repeat downloads are idempotent when every image still matches.
            verify_extracted(target, manifest)
            return target
        with tempfile.TemporaryDirectory(dir=destination) as temporary:
            source.extractall(temporary)
            staged = Path(temporary) / "dataset"
            verify_extracted(staged, manifest)
            os.replace(staged, target)
    return target


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--asset", choices=["dataset", "models", "all"], default="all")
    parser.add_argument("--destination", type=Path, default=Path("data"))
    args = parser.parse_args()
    metadata = json.loads(
        importlib.resources.files("bird_classifier").joinpath("assets.json").read_text()
    )
    keys = (
        ["dataset"]
        if args.asset == "dataset"
        else ["model_a", "model_b"]
        if args.asset == "models"
        else ["dataset", "model_a", "model_b"]
    )
    for key in keys:
        asset = metadata["assets"][key]
        folder = "archives" if key == "dataset" else "models"
        path = args.destination / folder / asset["filename"]
        print(f"Downloading/verifying {asset['filename']} ({asset['bytes']:,} bytes)", flush=True)
        download_file(asset["url"], path, asset["sha256"], asset["bytes"])
        if key == "dataset":
            print(f"Dataset ready: {extract_dataset(path, args.destination)}", flush=True)
        else:
            print(f"Model ready: {path}", flush=True)


if __name__ == "__main__":
    main()
