"""Check released artifact integrity and archived prediction comparisons."""

import hashlib
import json
import zipfile

import pytest

from bird_classifier.artifacts import download_file, extract_dataset
from bird_classifier.predict import compare_predictions, write_submission


def test_local_download_checks_hash_and_reuses_verified_file(tmp_path):
    source = tmp_path / "source.bin"
    source.write_bytes(b"educational artifact")
    target = tmp_path / "cache" / "asset.bin"
    checksum = hashlib.sha256(source.read_bytes()).hexdigest()
    download_file(source.as_uri(), target, checksum, source.stat().st_size)
    assert target.read_bytes() == source.read_bytes()
    download_file(source.as_uri(), target, checksum, source.stat().st_size)
    target.write_bytes(b"changed")
    with pytest.raises(ValueError, match="Existing file differs"):
        download_file(source.as_uri(), target, checksum, source.stat().st_size)


def test_download_rejects_wrong_hash_without_installing_file(tmp_path):
    source = tmp_path / "source.bin"
    source.write_bytes(b"not the requested bytes")
    target = tmp_path / "output.bin"
    with pytest.raises(ValueError, match="SHA-256"):
        download_file(source.as_uri(), target, "0" * 64, source.stat().st_size)
    assert not target.exists() and not target.with_suffix(".bin.part").exists()


def test_dataset_extraction_is_verified_idempotent_and_detects_changes(tmp_path):
    image = b"fixture bytes; no source photographs needed"
    manifest = {
        "images": [
            {
                "path": "val/0000.jpg",
                "bytes": len(image),
                "sha256": hashlib.sha256(image).hexdigest(),
            }
        ]
    }
    archive = tmp_path / "dataset.zip"
    with zipfile.ZipFile(archive, "w") as bundle:
        bundle.writestr("dataset/val/0000.jpg", image)
        bundle.writestr("dataset/DATASET_MANIFEST.json", json.dumps(manifest))
    target = extract_dataset(archive, tmp_path / "data")
    assert (target / "val/0000.jpg").read_bytes() == image
    assert extract_dataset(archive, tmp_path / "data") == target
    (target / "val/0000.jpg").write_bytes(b"modified")
    with pytest.raises(ValueError):
        extract_dataset(archive, tmp_path / "data")


def test_dataset_extraction_rejects_parent_paths(tmp_path):
    archive = tmp_path / "unsafe.zip"
    with zipfile.ZipFile(archive, "w") as bundle:
        bundle.writestr("dataset/../../outside.txt", b"escape")
    with pytest.raises(ValueError, match="Unsafe"):
        extract_dataset(archive, tmp_path / "data")
    assert not (tmp_path / "outside.txt").exists()


def test_prediction_comparison_reports_disagreement_without_claiming_f1(tmp_path):
    reference = tmp_path / "reference.csv"
    write_submission(reference, [("0000", 3), ("0001", 4)], expected_count=2)
    result = compare_predictions([("0000", 3), ("0001", 9)], reference)
    assert result["matching_predictions"] == 1 and result["agreement"] == 0.5
    assert result["differences"] == [
        {"image_id": "0001", "historical_class": 4, "predicted_class": 9}
    ]
    assert "not ground-truth F1" in result["interpretation"]
    with pytest.raises(ValueError, match="missing"):
        compare_predictions([("0002", 3)], reference)
