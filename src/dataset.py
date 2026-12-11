"""CIFAKE image loaders and optional streaming Tiny-GenImage loaders."""
from collections.abc import Iterable, Iterator, Mapping
from pathlib import Path
from typing import Any

import pandas as pd
from datasets import load_dataset
from PIL import Image
import torch
from torch.utils.data import DataLoader, Dataset, IterableDataset

from . import config
from .transforms import augment, to_tensor
from .utils import load_rgb

TINY_GENIMAGE_REPO = "TheKernel01/Tiny-GenImage"
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp"}


def index_images(data_dir: Path | None = None) -> pd.DataFrame:
    """Index CIFAKE's train/test REAL and FAKE folders."""
    data_dir = config.CIFAKE_DATA if data_dir is None else Path(data_dir)
    rows = []
    for split in ("train", "test"):
        for class_name, label in config.CLASS_TO_INDEX.items():
            class_dir = Path(data_dir) / split / class_name
            if not class_dir.is_dir():
                raise FileNotFoundError(f"Expected CIFAKE class folder: {class_dir}")
            for path in class_dir.rglob("*"):
                if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS:
                    rows.append(
                        {
                            "path": str(path),
                            "generator": "cifake",
                            "source": split,
                            "label": label,
                            "ext": path.suffix.lower(),
                        }
                    )

    if not rows:
        raise FileNotFoundError(f"No CIFAKE images found under {data_dir}.")
    return pd.DataFrame(rows)


class ImageDS(Dataset):
    def __init__(self, df: pd.DataFrame, train: bool = False, corrupt=None):
        self.df = df.reset_index(drop=True)
        self.train = train
        self.corrupt = corrupt

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int]:
        row = self.df.iloc[index]
        image = load_rgb(row.path)
        if self.train:
            image = augment(image)
        if self.corrupt is not None:
            image = self.corrupt(image)
        return to_tensor(image), int(row.label)


def loader(
    df: pd.DataFrame,
    train: bool = False,
    batch_size: int = config.BATCH_SIZE,
    corrupt=None,
) -> DataLoader:
    if batch_size < 1:
        raise ValueError("batch_size must be greater than zero.")
    return DataLoader(
        ImageDS(df, train, corrupt),
        batch_size=batch_size,
        shuffle=train,
        num_workers=config.NUM_WORKERS,
        pin_memory=torch.cuda.is_available(),
    )


def _binary_label(value: Any) -> int:
    if isinstance(value, str):
        labels = {"real": 0, "fake": 1, "ai": 1}
        label = labels.get(value.strip().lower())
        if label is None:
            raise ValueError(f"Unknown Tiny-GenImage binary label: {value!r}")
        return label

    try:
        label = int(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Invalid Tiny-GenImage binary label: {value!r}") from exc

    if label not in (0, 1) or value != label:
        raise ValueError(f"Invalid Tiny-GenImage binary label: {value!r}")
    return label


class _TinyGenImageStream(IterableDataset):
    def __init__(self, records: Iterable[Mapping[str, Any]], image_size: int) -> None:
        self.records = records
        self.transform = to_tensor
        self.image_size = image_size

    def __iter__(self) -> Iterator[dict[str, torch.Tensor]]:
        from torchvision import transforms

        resize = transforms.Resize((self.image_size, self.image_size))
        for record in self.records:
            image = record["image"]
            if not isinstance(image, Image.Image):
                raise TypeError("Tiny-GenImage's image feature must decode to a PIL image.")

            yield {
                "image": self.transform(resize(image.convert("RGB"))),
                "label": torch.tensor(_binary_label(record["label"]), dtype=torch.long),
                "generator": torch.tensor(int(record["generator"]), dtype=torch.long),
            }


def create_tiny_genimage_dataloaders(
    batch_size: int = config.BATCH_SIZE,
    image_size: int = config.IMAGE_SIZE,
    shuffle_buffer_size: int = 10_000,
) -> tuple[DataLoader, DataLoader]:
    """Create train/validation loaders that stream samples from Hugging Face."""
    if batch_size < 1:
        raise ValueError("batch_size must be greater than zero.")
    if image_size < 1:
        raise ValueError("image_size must be greater than zero.")
    if shuffle_buffer_size < 1:
        raise ValueError("shuffle_buffer_size must be greater than zero.")

    train_stream = load_dataset(
        TINY_GENIMAGE_REPO, split="train", streaming=True
    ).shuffle(seed=config.SEED, buffer_size=shuffle_buffer_size)
    validation_stream = load_dataset(
        TINY_GENIMAGE_REPO, split="validation", streaming=True
    )

    train_loader = DataLoader(
        _TinyGenImageStream(train_stream, image_size),
        batch_size=batch_size,
        num_workers=0,
    )
    validation_loader = DataLoader(
        _TinyGenImageStream(validation_stream, image_size),
        batch_size=batch_size,
        num_workers=0,
    )
    return train_loader, validation_loader


def create_tiny_genimage_validation_loader(
    batch_size: int = config.BATCH_SIZE,
    image_size: int = config.IMAGE_SIZE,
) -> DataLoader:
    """Create the untouched external validation loader for final evaluation."""
    if batch_size < 1 or image_size < 1:
        raise ValueError("batch_size and image_size must be greater than zero.")
    stream = load_dataset(
        TINY_GENIMAGE_REPO, split="validation", streaming=True
    )
    return DataLoader(
        _TinyGenImageStream(stream, image_size),
        batch_size=batch_size,
        num_workers=0,
    )
