from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Callable, List, Optional, Tuple

import numpy as np
import rasterio
import torch
from rasterio.enums import Resampling
from torch.utils.data import Dataset


def _load_geotiff(path: str) -> np.ndarray:
    """
    Load a GeoTIFF as a numpy array with shape (C, H, W).
    """
    with rasterio.open(path) as src:
        data = src.read(out_dtype=np.float32)
    return data


def _normalize_sar(x: np.ndarray) -> np.ndarray:
    """
    Basic SAR normalization: per-channel mean-std normalization.
    Assumes input shape (C, H, W).
    """
    x = np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)
    c, _, _ = x.shape
    for i in range(c):
        channel = x[i]
        mean = channel.mean()
        std = channel.std()
        if std < 1e-6:
            std = 1.0
        x[i] = (channel - mean) / std
    return x


@dataclass
class OilSpillSample:
    image: torch.Tensor  # (C, H, W), float32
    mask: torch.Tensor  # (1, H, W) or (K, H, W), float32 or long
    image_path: str
    mask_path: str


class OilSpillGeoTIFFDataset(Dataset):
    """
    Dataset for Sentinel-1 GeoTIFF SAR images and corresponding label masks.

    Expected directory layout (default):
        root/
          images/
            <id>.tif
          masks/
            <id>.tif  (same spatial size and projection)
    """

    def __init__(
        self,
        root: str,
        image_dir: str = "images",
        mask_dir: str = "masks",
        transform: Optional[Callable[[torch.Tensor, torch.Tensor], Tuple[torch.Tensor, torch.Tensor]]] = None,
        mask_as_long: bool = False,
    ) -> None:
        super().__init__()
        self.root = root
        self.image_dir = os.path.join(root, image_dir)
        self.mask_dir = os.path.join(root, mask_dir)
        self.transform = transform
        self.mask_as_long = mask_as_long

        self.ids: List[str] = self._collect_ids()

    def _collect_ids(self) -> List[str]:
        image_files = [
            f for f in os.listdir(self.image_dir) if f.lower().endswith((".tif", ".tiff"))
        ]
        ids = [os.path.splitext(f)[0] for f in image_files]
        ids.sort()
        return ids

    def __len__(self) -> int:
        return len(self.ids)

    def _load_pair(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor, str, str]:
        sample_id = self.ids[idx]
        img_path = os.path.join(self.image_dir, sample_id + ".tif")
        if not os.path.exists(img_path):
            img_path = os.path.join(self.image_dir, sample_id + ".tiff")

        msk_path = os.path.join(self.mask_dir, sample_id + ".tif")
        if not os.path.exists(msk_path):
            msk_path = os.path.join(self.mask_dir, sample_id + ".tiff")

        image_np = _load_geotiff(img_path)
        mask_np = _load_geotiff(msk_path)

        # Normalize SAR intensities
        image_np = _normalize_sar(image_np)

        # Ensure mask has shape (1, H, W) for binary;
        # if multi-class, user can adapt this.
        if mask_np.ndim == 2:
            mask_np = mask_np[None, ...]

        image = torch.from_numpy(image_np.astype(np.float32))
        if self.mask_as_long:
            mask = torch.from_numpy(mask_np.astype(np.int64))
        else:
            mask = torch.from_numpy(mask_np.astype(np.float32))

        return image, mask, img_path, msk_path

    def __getitem__(self, idx: int) -> OilSpillSample:
        image, mask, img_path, msk_path = self._load_pair(idx)

        if self.transform is not None:
            image, mask = self.transform(image, mask)

        return OilSpillSample(
            image=image,
            mask=mask,
            image_path=img_path,
            mask_path=msk_path,
        )


class RandomFlipRotate:
    """
    Simple data augmentation: random horizontal/vertical flips and 90-degree rotations.
    Works on tensors of shape (C, H, W).
    """

    def __call__(
        self, image: torch.Tensor, mask: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        if torch.rand(1) < 0.5:
            image = torch.flip(image, dims=[2])
            mask = torch.flip(mask, dims=[2])
        if torch.rand(1) < 0.5:
            image = torch.flip(image, dims=[1])
            mask = torch.flip(mask, dims=[1])
        # random rotation by k * 90 degrees
        k = int(torch.randint(0, 4, (1,)).item())
        if k:
            image = torch.rot90(image, k=k, dims=[1, 2])
            mask = torch.rot90(mask, k=k, dims=[1, 2])
        return image, mask


if __name__ == "__main__":
    # Basic sanity check; adjust root path as needed before running directly.
    dataset = OilSpillGeoTIFFDataset(root="data/raw", transform=RandomFlipRotate())
    print("Number of samples:", len(dataset))
    if len(dataset) > 0:
        sample = dataset[0]
        print("Image shape:", sample.image.shape)
        print("Mask shape:", sample.mask.shape)

