"""Dataset portátil (CSV com rel_path), transformações compatíveis com DenseNet-121 e seeds."""
from __future__ import annotations

import os
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms

# Estatísticas oficiais de DenseNet121_Weights.IMAGENET1K_V1 (torchvision)
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

ARCH_SPECS = {
    "densenet121": {"img_size": 224, "resize_size": 256, "mean": IMAGENET_MEAN, "std": IMAGENET_STD},
    "densenet169": {"img_size": 224, "resize_size": 256, "mean": IMAGENET_MEAN, "std": IMAGENET_STD},
    "densenet201": {"img_size": 224, "resize_size": 256, "mean": IMAGENET_MEAN, "std": IMAGENET_STD},
    "resnet50": {"img_size": 224, "resize_size": 232, "mean": IMAGENET_MEAN, "std": IMAGENET_STD},
}


def set_seed(seed: int = 42) -> None:
    """Fixa seeds globais (Python, NumPy e PyTorch) para máxima reprodutibilidade."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def seed_worker(worker_id: int) -> None:
    """Seed determinística para workers do DataLoader."""
    worker_seed = torch.initial_seed() % 2**32
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def get_transforms(
    img_size: int = 224,
    resize_size: int = 256,
    mean: tuple[float, float, float] = IMAGENET_MEAN,
    std: tuple[float, float, float] = IMAGENET_STD,
):
    """Retorna (train_tf, eval_tf) alinhados aos pesos pré-treinados DenseNet121_Weights.IMAGENET1K_V1.

    Nota: a conversão para RGB ocorre em CSVImageDataset.__getitem__ (evita transforms.Lambda,
    garantindo compatibilidade com num_workers > 0 no Windows/Linux/Colab).
    """
    norm = transforms.Normalize(mean=mean, std=std)
    train_tf = transforms.Compose([
        transforms.Resize(resize_size),
        transforms.RandomResizedCrop(img_size, scale=(0.8, 1.0), ratio=(0.9, 1.1)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.ToTensor(),
        norm,
    ])
    eval_tf = transforms.Compose([
        transforms.Resize(resize_size),
        transforms.CenterCrop(img_size),
        transforms.ToTensor(),
        norm,
    ])
    return train_tf, eval_tf


def denormalize(
    tensor: torch.Tensor,
    mean: tuple[float, float, float] = IMAGENET_MEAN,
    std: tuple[float, float, float] = IMAGENET_STD,
) -> torch.Tensor:
    """Desfaz a normalização ImageNet apenas para visualização. Aceita (C,H,W) ou (B,C,H,W)."""
    shape = (1, 3, 1, 1) if tensor.ndim == 4 else (3, 1, 1)
    m = torch.tensor(mean, dtype=tensor.dtype, device=tensor.device).view(*shape)
    s = torch.tensor(std, dtype=tensor.dtype, device=tensor.device).view(*shape)
    return (tensor * s + m).clamp(0.0, 1.0)


class CSVImageDataset(Dataset):
    """Dataset PyTorch baseado em manifesto CSV portátil (`rel_path`, `label`, `label_idx`)."""

    def __init__(self, csv_path: str | Path, data_dir: str | Path, transform=None, return_meta: bool = False):
        self.df = pd.read_csv(csv_path)
        self.data_dir = Path(data_dir)
        self.transform = transform
        self.return_meta = return_meta

    def __len__(self) -> int:
        return len(self.df)

    def _resolve_path(self, row: pd.Series) -> Path:
        if "rel_path" in row and pd.notna(row["rel_path"]):
            return self.data_dir / Path(row["rel_path"])
        return Path(row["path"])

    def __getitem__(self, idx: int):
        row = self.df.iloc[idx]
        full_path = self._resolve_path(row)
        with Image.open(full_path) as im:
            img = im.convert("RGB")
        if self.transform is not None:
            img = self.transform(img)
        label_idx = int(row["label_idx"])
        if self.return_meta:
            rel = row["rel_path"] if "rel_path" in row else str(full_path)
            return img, label_idx, rel
        return img, label_idx
