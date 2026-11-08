"""Behavior checks for the refactored local implementations."""

import csv
import random

import numpy as np
import pytest
import torch
from PIL import Image
from torch import nn

from bird_classifier.data import (
    BirdPredictionDataset,
    TTATransform,
    data_fingerprint,
    validate_class_map,
)
from bird_classifier.data_audit import audit
from bird_classifier.predict import conditional_predict, write_submission
from bird_classifier.runtime import capture_rng, restore_rng, save_checkpoint, setup


class ConfidenceModel(nn.Module):
    def __init__(self, second=False):
        super().__init__()
        self.seen = 0
        self.second = second

    def forward(self, x):
        self.seen += len(x)
        if self.second:
            return torch.tensor([0.0, 5.0]).expand(len(x), -1)
        logits = torch.zeros(len(x), 2)
        logits[:, 0] = x[:, 0, 0, 0] * 5
        return logits


def test_gating_skips_confident_images_and_agrees_with_serial_reference():
    views = torch.zeros(2, 6, 3, 2, 2)
    views[0] = 1
    a, b = ConfidenceModel(), ConfidenceModel(second=True)
    prediction, count = conditional_predict(a, b, views, chunk_size=4)
    assert prediction.tolist() == [0, 1]
    assert count == 1 and a.seen == 12 and b.seen == 6
    serial = [
        conditional_predict(ConfidenceModel(), ConfidenceModel(True), v[None])[0].item()
        for v in views
    ]
    assert prediction.tolist() == serial


def test_gate_threshold_boundary_and_invalid_threshold():
    views = torch.zeros(1, 2, 3, 2, 2)
    _, count = conditional_predict(ConfidenceModel(), ConfidenceModel(True), views, threshold=0.5)
    assert count == 1  # Exactly at the threshold still uses model B.
    with pytest.raises(ValueError):
        conditional_predict(ConfidenceModel(), ConfidenceModel(True), views, threshold=1.1)


def test_tta_views_are_flips_and_legacy_differs_from_true_zoom():
    image = Image.fromarray(
        np.random.default_rng(0).integers(0, 256, (300, 400, 3), dtype=np.uint8)
    )
    legacy = TTATransform()(image)
    zoom = TTATransform(mode="zoom")(image)
    assert legacy.shape == (6, 3, 224, 224)
    assert torch.equal(legacy[0].flip(-1), legacy[1])
    assert torch.equal(legacy[0], zoom[0])
    assert not torch.equal(legacy[4], zoom[4])


def test_dataset_detects_missing_ids_and_converts_grayscale(tmp_path):
    Image.new("L", (40, 40)).save(tmp_path / "0000.jpg")
    with pytest.raises(ValueError):
        BirdPredictionDataset(tmp_path, expected_count=2)
    dataset = BirdPredictionDataset(tmp_path, expected_count=1)
    assert dataset[0][1].shape == (6, 3, 224, 224)


def test_class_map_rejects_label_permutation():
    validate_class_map({"000_bird": 0, "001_bird": 1}, expected=2)
    with pytest.raises(ValueError):
        validate_class_map({"000_bird": 1, "001_bird": 0}, expected=2)


def test_data_manifest_and_recovery_fingerprint_detect_changed_image_bytes(tmp_path):
    from torchvision.datasets import ImageFolder

    train = tmp_path / "train" / "000_example"
    val = tmp_path / "val"
    train.mkdir(parents=True)
    val.mkdir()
    Image.new("RGB", (20, 20), "red").save(train / "sample.jpg")
    Image.new("RGB", (20, 20), "blue").save(val / "0000.jpg")
    before = audit(tmp_path)
    fingerprint = data_fingerprint(ImageFolder(tmp_path / "train"))
    assert before["counts"] == {"train": 1, "val": 1}
    assert before["images"][1]["class_id"] is None
    Image.new("RGB", (20, 20), "green").save(train / "sample.jpg")
    after = audit(tmp_path)
    assert after["images"][0]["sha256"] != before["images"][0]["sha256"]
    assert data_fingerprint(ImageFolder(tmp_path / "train")) != fingerprint


def test_submission_preserves_ids_and_rejects_partial_or_invalid_outputs(tmp_path):
    path = tmp_path / "submission.csv"
    write_submission(path, [("0000", 0), ("0001", 199)], expected_count=2)
    with path.open() as stream:
        rows = list(csv.DictReader(stream))
    assert rows[0] == {"image_id": "0000", "class_id": "0"}
    for invalid in [[("0000", 0)], [("0000", 200), ("0001", 1)], [("0001", 0), ("0000", 1)]]:
        with pytest.raises(ValueError):
            write_submission(path, invalid, expected_count=2)


def test_checkpoint_restores_optimizer_scheduler_and_rng(tmp_path):
    setup("cpu", 7)
    model = nn.Linear(2, 1)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.01)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, 1, gamma=0.8)
    generator = torch.Generator().manual_seed(9)
    x = torch.ones(2, 2)

    def step(net, opt, sched):
        opt.zero_grad(set_to_none=True)
        net(x).square().sum().backward()
        opt.step()
        sched.step()

    step(model, optimizer, scheduler)
    path = tmp_path / "state.pt"
    save_checkpoint(
        path,
        {
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "rng": capture_rng(generator),
        },
    )
    expected = (
        random.random(),
        np.random.rand(),
        torch.rand(2),
        torch.rand(2, generator=generator),
    )
    step(model, optimizer, scheduler)
    checkpoint = torch.load(path, weights_only=True)
    resumed = nn.Linear(2, 1)
    resumed.load_state_dict(checkpoint["model"])
    resumed_optimizer = torch.optim.AdamW(resumed.parameters(), lr=0.01)
    resumed_scheduler = torch.optim.lr_scheduler.StepLR(resumed_optimizer, 1, gamma=0.8)
    resumed_optimizer.load_state_dict(checkpoint["optimizer"])
    resumed_scheduler.load_state_dict(checkpoint["scheduler"])
    restore_rng(checkpoint["rng"], generator)
    actual = (random.random(), np.random.rand(), torch.rand(2), torch.rand(2, generator=generator))
    assert actual[:2] == expected[:2]
    assert torch.equal(actual[2], expected[2]) and torch.equal(actual[3], expected[3])
    step(resumed, resumed_optimizer, resumed_scheduler)
    for expected_parameter, actual_parameter in zip(model.parameters(), resumed.parameters()):
        torch.testing.assert_close(actual_parameter, expected_parameter, rtol=0, atol=0)
