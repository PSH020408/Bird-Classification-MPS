"""Bird dataset splits and deterministic TTA. PARK, SEHO."""

import hashlib
import re
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from sklearn.model_selection import train_test_split
from torch.utils.data import Dataset, Subset
from torchvision import datasets, transforms
from torchvision.transforms import functional as TF

from .runtime import file_hash

MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)
MODEL_NAMES = {
    "convnext": "convnextv2_base.fcmae_ft_in22k_in1k",
    "swin": "swin_base_patch4_window7_224.ms_in22k_ft_in1k",
}


def data_fingerprint(dataset):
    """Bind recovery to ordered relative image paths, class IDs and actual image bytes."""
    root = Path(dataset.root).resolve()
    digest = hashlib.sha256()
    for filename, label in dataset.samples:
        relative = Path(filename).resolve().relative_to(root).as_posix()
        digest.update(f"{relative}\0{label}\0{file_hash(filename)}\n".encode())
    return digest.hexdigest()


def validate_class_map(mapping, expected=200):
    """Fail if sorted folder order could silently permute competition class IDs."""
    if len(mapping) != expected or sorted(mapping.values()) != list(range(expected)):
        raise ValueError(f"Expected {expected} contiguous class indices")
    for name, index in mapping.items():
        if not name.startswith(f"{index:03d}_"):
            raise ValueError(f"Folder prefix and class index disagree: {name} -> {index}")


def split_datasets(train_dir, val_fraction=0.1, seed=42):
    """Use separate dataset objects so only the training subset receives augmentation."""
    train_transform = transforms.Compose(
        [
            transforms.RandomResizedCrop(224, scale=(0.6, 1.0)),
            transforms.RandomHorizontalFlip(),
            transforms.ColorJitter(0.3, 0.3, 0.3, 0.05),
            transforms.RandomGrayscale(p=0.05),
            transforms.ToTensor(),
            transforms.Normalize(MEAN, STD),
            transforms.RandomErasing(p=0.25, scale=(0.02, 0.2)),
        ]
    )
    eval_transform = transforms.Compose(
        [
            transforms.Resize((256, 256)),
            transforms.CenterCrop(224),
            transforms.ToTensor(),
            transforms.Normalize(MEAN, STD),
        ]
    )
    train = datasets.ImageFolder(train_dir, transform=train_transform)
    validation = datasets.ImageFolder(train_dir, transform=eval_transform)
    validate_class_map(train.class_to_idx)
    train_idx, val_idx = train_test_split(
        np.arange(len(train)), test_size=val_fraction, stratify=train.targets, random_state=seed
    )
    return Subset(train, train_idx.tolist()), Subset(validation, val_idx.tolist())


class TTATransform:
    """Legacy reproduces the submitted transform; zoom changes the actual crop area."""

    def __init__(self, scales=(1.0, 0.96, 0.92), mode="legacy"):
        if mode not in {"legacy", "zoom"} or not scales or any(not 0 < s <= 1 for s in scales):
            raise ValueError("Use mode legacy/zoom and crop scales in (0, 1]")
        self.scales = tuple(scales)
        self.mode = mode

    def __call__(self, image):
        views = []
        for scale in self.scales:
            size = int(224 * scale)
            # Legacy scales Resize and CenterCrop together: their ratio stays near 224/256.
            resize = int(size * 256 / 224) if self.mode == "legacy" else 256
            view = TF.resize(image, [resize, resize])
            view = TF.center_crop(view, [size, size])
            view = TF.resize(view, [224, 224])
            normal = TF.normalize(TF.to_tensor(view), MEAN, STD)
            views.extend([normal, normal.flip(-1)])
        return torch.stack(views)


class BirdPredictionDataset(Dataset):
    """Decode each image once and keep its four-digit ID separate from predicted labels."""

    def __init__(self, directory, transform=None, expected_count=1400):
        self.files = sorted(Path(directory).glob("*.jpg"))
        if not self.files:
            raise ValueError(f"No JPG images found in {directory}")
        ids = [p.stem for p in self.files]
        if any(not re.fullmatch(r"\d{4}", i) for i in ids) or len(set(ids)) != len(ids):
            raise ValueError("Image IDs must be unique four-digit numbers")
        if expected_count is not None and ids != [f"{i:04d}" for i in range(expected_count)]:
            raise ValueError(f"Expected every image from 0000 through {expected_count - 1:04d}")
        self.transform = transform or TTATransform()

    def __len__(self):
        return len(self.files)

    def __getitem__(self, index):
        path = self.files[index]
        with Image.open(path) as image:
            views = self.transform(image.convert("RGB"))
        return path.stem, views
