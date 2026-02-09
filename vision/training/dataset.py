"""Dataset with validation for plant disease training data.

Expects a CSV with columns: image,disease
"""
from __future__ import annotations

from pathlib import Path
from typing import Callable, Dict, Optional, Tuple, List

import pandas as pd
from PIL import Image
import torch
from torch.utils.data import Dataset


class PlantDiseaseDataset(Dataset):
    def __init__(
        self,
        csv_file: str | Path,
        image_dir: str | Path,
        transform: Optional[Callable] = None,
        class_to_idx: Optional[Dict[str, int]] = None,
    ):
        self.csv_file = Path(csv_file)
        self.image_dir = Path(image_dir)
        self.transform = transform

        if not self.csv_file.exists():
            raise FileNotFoundError(f"CSV file not found: {self.csv_file}")
        if not self.image_dir.exists():
            raise FileNotFoundError(f"Image dir not found: {self.image_dir}")

        self.df = pd.read_csv(self.csv_file)
        self._validate_dataframe()

        # Build class mapping if needed
        self.class_to_idx = class_to_idx or self._build_class_to_idx()

    def _validate_dataframe(self):
        required = {"image", "disease"}
        if not required.issubset(set(self.df.columns)):
            missing = required - set(self.df.columns)
            raise ValueError(f"CSV missing required columns: {missing}")

        # Check that images exist
        missing_files: List[str] = []
        for p in self.df["image"]:
            if not (self.image_dir / p).exists():
                missing_files.append(str(p))
        if missing_files:
            raise FileNotFoundError(f"Missing image files ({len(missing_files)}): {missing_files[:5]}")

    def _build_class_to_idx(self) -> Dict[str, int]:
        classes = sorted(self.df["disease"].unique().tolist())
        return {c: i for i, c in enumerate(classes)}

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        row = self.df.iloc[idx]
        img_path = self.image_dir / row["image"]
        image = Image.open(img_path).convert("RGB")

        if self.transform:
            image = self.transform(image)

        label = torch.zeros(len(self.class_to_idx), dtype=torch.float32)
        label[self.class_to_idx[row["disease"]]] = 1.0

        return image, label


__all__ = ["PlantDiseaseDataset"]