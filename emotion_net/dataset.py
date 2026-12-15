from __future__ import annotations

import io
from typing import Any

import numpy as np
import torch
from datasets import DatasetDict, load_dataset
from PIL import Image
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

from emotion_net import EMOTION_CLASSES, IMAGENET_MEAN, IMAGENET_STD

HF_CANDIDATES = (
    "Jeneral/fer-2013",
    "abhilash88/fer2013-enhanced",
    "Aaryan333/fer2013_train_publicTest_privateTest",
)

LABEL_ALIASES = {
    "anger": "angry",
    "angry": "angry",
    "disgust": "disgust",
    "fear": "fear",
    "happy": "happy",
    "happiness": "happy",
    "sad": "sad",
    "sadness": "sad",
    "surprise": "surprise",
    "surprised": "surprise",
    "neutral": "neutral",
}


def get_train_transforms(image_size: int = 112) -> transforms.Compose:
    return transforms.Compose(
        [
            transforms.Resize((image_size, image_size)),
            transforms.RandomHorizontalFlip(),
            transforms.RandomRotation(10),
            transforms.ColorJitter(brightness=0.2, contrast=0.2),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]
    )


def get_eval_transforms(image_size: int = 112) -> transforms.Compose:
    return transforms.Compose(
        [
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]
    )


def _load_fer_dataset() -> DatasetDict:
    last_err: Exception | None = None
    for repo in HF_CANDIDATES:
        try:
            ds = load_dataset(repo)
            if isinstance(ds, DatasetDict) and len(ds) > 0:
                return ds
        except Exception as exc:
            last_err = exc
    raise RuntimeError(f"Failed to load FER-2013 from HuggingFace: {last_err}")


def _to_pil_rgb(sample: dict[str, Any]) -> Image.Image:
    for key in ("image", "img", "jpg", "png"):
        if key in sample and sample[key] is not None:
            val = sample[key]
            if isinstance(val, Image.Image):
                return val.convert("RGB")
            if isinstance(val, dict) and "bytes" in val:
                return Image.open(io.BytesIO(val["bytes"])).convert("RGB")
            if isinstance(val, (bytes, bytearray)):
                return Image.open(io.BytesIO(val)).convert("RGB")
    if "img_bytes" in sample and sample["img_bytes"] is not None:
        return Image.open(io.BytesIO(sample["img_bytes"])).convert("RGB")
    if "pixels" in sample and sample["pixels"] is not None:
        arr = np.fromstring(sample["pixels"], sep=" ", dtype=np.uint8).reshape(48, 48)
        return Image.fromarray(arr, mode="L").convert("RGB")
    raise KeyError(f"Unsupported sample image format: {list(sample.keys())}")


def _to_label_idx(sample: dict[str, Any], label_names: list[str] | None) -> int:
    raw = sample.get("label", sample.get("emotion"))
    if raw is None:
        raise KeyError(f"No label/emotion key in sample: {list(sample.keys())}")
    if isinstance(raw, str):
        norm = LABEL_ALIASES.get(raw.strip().lower(), raw.strip().lower())
        return EMOTION_CLASSES.index(norm)
    idx = int(raw)
    if label_names and 0 <= idx < len(label_names):
        norm = LABEL_ALIASES.get(label_names[idx].strip().lower(), label_names[idx].strip().lower())
        return EMOTION_CLASSES.index(norm)
    return idx


class FER2013Dataset(Dataset):
    def __init__(
        self,
        hf_split,
        indices: list[int] | None = None,
        transform: transforms.Compose | None = None,
    ) -> None:
        self.ds = hf_split
        self.indices = indices if indices is not None else list(range(len(hf_split)))
        self.transform = transform

        label_feat = hf_split.features.get("label") or hf_split.features.get("emotion")
        self.label_names = getattr(label_feat, "names", None)

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, int]:
        sample = self.ds[self.indices[idx]]
        img = _to_pil_rgb(sample)
        label = _to_label_idx(sample, self.label_names)
        if self.transform is not None:
            img = self.transform(img)
        return img, label

    def get_all_labels(self) -> list[int]:
        col = "label" if "label" in self.ds.column_names else "emotion"
        raw_vals = self.ds[col]
        if self.label_names:
            mapping = [
                EMOTION_CLASSES.index(LABEL_ALIASES.get(n.strip().lower(), n.strip().lower()))
                for n in self.label_names
            ]
            return [mapping[int(raw_vals[i])] for i in self.indices]
        if isinstance(raw_vals[0], str):
            return [
                EMOTION_CLASSES.index(LABEL_ALIASES.get(raw_vals[i].strip().lower(), raw_vals[i].strip().lower()))
                for i in self.indices
            ]
        return [int(raw_vals[i]) for i in self.indices]


def compute_class_weights(labels: list[int], num_classes: int = 7) -> torch.Tensor:
    counts = np.bincount(labels, minlength=num_classes).astype(np.float32)
    counts = np.maximum(counts, 1.0)
    weights = len(labels) / (num_classes * counts)
    return torch.tensor(weights, dtype=torch.float32)


def build_datasets(image_size: int = 112, seed: int = 42) -> tuple[FER2013Dataset, FER2013Dataset, FER2013Dataset]:
    ds_dict = _load_fer_dataset()
    keys = {k.lower(): k for k in ds_dict.keys()}

    train_key = keys.get("train")
    val_key = keys.get("validation") or keys.get("val") or keys.get("publictest")
    test_key = keys.get("test") or keys.get("privatetest")

    if train_key is None or test_key is None:
        raise RuntimeError(f"Unexpected FER-2013 splits: {list(ds_dict.keys())}")

    train_tf = get_train_transforms(image_size)
    eval_tf = get_eval_transforms(image_size)

    if val_key is not None:
        train_ds = FER2013Dataset(ds_dict[train_key], transform=train_tf)
        val_ds = FER2013Dataset(ds_dict[val_key], transform=eval_tf)
        test_ds = FER2013Dataset(ds_dict[test_key], transform=eval_tf)
        return train_ds, val_ds, test_ds

    full_train = FER2013Dataset(ds_dict[train_key], transform=None)
    all_labels = full_train.get_all_labels()
    all_indices = list(range(len(ds_dict[train_key])))
    train_idx, val_idx = train_test_split(
        all_indices, test_size=0.10, stratify=all_labels, random_state=seed
    )
    train_ds = FER2013Dataset(ds_dict[train_key], indices=train_idx, transform=train_tf)
    val_ds = FER2013Dataset(ds_dict[train_key], indices=val_idx, transform=eval_tf)
    test_ds = FER2013Dataset(ds_dict[test_key], transform=eval_tf)
    return train_ds, val_ds, test_ds


def build_dataloaders(
    batch_size: int = 128,
    image_size: int = 112,
    seed: int = 42,
    num_workers: int = 0,
) -> tuple[DataLoader, DataLoader, DataLoader, torch.Tensor]:
    train_ds, val_ds, test_ds = build_datasets(image_size=image_size, seed=seed)
    class_weights = compute_class_weights(train_ds.get_all_labels(), num_classes=len(EMOTION_CLASSES))
    pin_mem = torch.cuda.is_available()

    train_loader = DataLoader(
        train_ds, batch_size=batch_size, shuffle=True, num_workers=num_workers, pin_memory=pin_mem
    )
    val_loader = DataLoader(
        val_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=pin_mem
    )
    test_loader = DataLoader(
        test_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=pin_mem
    )
    return train_loader, val_loader, test_loader, class_weights
