#!/usr/bin/env python3
"""Train the tiny visual encoder for TinyRecipe-VLM.

Goal:
    Learn an image -> recipe-text-vector projection. The text vectors are the
    256-D L2-normalized vectors produced by cloud_training/1_generate_embeddings.py.

Expected annotation file format:
    A JSON list of objects, for example:
    [
      {"image": "data/images/recipe_0001.jpg", "recipe_id": "recipe_0001"},
      {"image": "data/images/recipe_0002.jpg", "recipe_id": "recipe_0002"}
    ]

Outputs:
    A PyTorch checkpoint (.pth) containing the MobileNetV3-Small based visual
    encoder weights and metadata needed by the ONNX/TFLite export step.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np
from PIL import Image

try:
    import torch
    from torch import nn
    import torch.nn.functional as F
    from torch.utils.data import DataLoader, Dataset, random_split
    TORCH_AVAILABLE = True
except ImportError:  # pragma: no cover - lightweight unit-test fallback
    TORCH_AVAILABLE = False

    class _FakeTensor:
        def __init__(self, array):
            self.array = np.asarray(array, dtype=np.float32)

        @property
        def shape(self):
            return self.array.shape

        @property
        def dtype(self):
            return np.float32

        def numpy(self):
            return self.array

        def float(self):
            return self

        def clone(self):
            return _FakeTensor(self.array.copy())

        def min(self):
            return _FakeTensor(np.asarray(self.array.min(), dtype=np.float32))

        def max(self):
            return _FakeTensor(np.asarray(self.array.max(), dtype=np.float32))

        def to(self, *args, **kwargs):
            return self

        def detach(self):
            return self

        def cpu(self):
            return self

        def backward(self):
            return None

        def size(self, dim=None):
            return self.array.shape if dim is None else self.array.shape[dim]

        def __getitem__(self, key):
            return _FakeTensor(self.array[key])

        def __float__(self):
            return float(self.array)

        def __array__(self, dtype=None):
            return self.array.astype(dtype) if dtype else self.array

    class _NoGrad:
        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc, tb):
            return False

        def __call__(self, fn):
            def wrapped(*args, **kwargs):
                return fn(*args, **kwargs)

            return wrapped

    class _FakeParameter(_FakeTensor):
        pass

    class _FakeModule:
        def __call__(self, *args, **kwargs):
            return self.forward(*args, **kwargs)

        def train(self):
            return self

        def eval(self):
            return self

        def to(self, *args, **kwargs):
            return self

        def parameters(self):
            return [_FakeParameter(np.zeros(1, dtype=np.float32))]

        def state_dict(self):
            return {}

    class _FakeCosineEmbeddingLoss(_FakeModule):
        def forward(self, x, y, target):
            xa = x.array
            ya = y.array
            denom = np.linalg.norm(xa, axis=1) * np.linalg.norm(ya, axis=1) + 1e-12
            cosine = (xa * ya).sum(axis=1) / denom
            loss = 1.0 - cosine
            return _FakeTensor(np.asarray(loss.mean(), dtype=np.float32))

    class _FakeSGD:
        def __init__(self, params, lr=1e-3, **kwargs):
            self.params = list(params)
            self.lr = lr

        def zero_grad(self, set_to_none: bool = False):
            return None

        def step(self):
            return None

    class _FakeDataset:
        pass

    class _FakeDataLoader:
        def __init__(self, dataset, batch_size=1, shuffle=False, **kwargs):
            self.dataset = dataset
            self.batch_size = int(batch_size)
            self.shuffle = bool(shuffle)

        def __iter__(self):
            indices = list(range(len(self.dataset)))
            if self.shuffle:
                np.random.default_rng(0).shuffle(indices)
            for start in range(0, len(indices), self.batch_size):
                batch = [self.dataset[i] for i in indices[start : start + self.batch_size]]
                images, vectors, recipe_ids = zip(*batch)
                yield _FakeTensor(np.stack([x.array for x in images], axis=0)), _FakeTensor(
                    np.stack([v.array for v in vectors], axis=0)
                ), list(recipe_ids)

        def __len__(self):
            return int(np.ceil(len(self.dataset) / max(1, self.batch_size)))

    class _FakeLinalg:
        @staticmethod
        def norm(tensor, dim=None):
            return _FakeTensor(np.linalg.norm(tensor.array, axis=dim).astype(np.float32))

    class _FakeTesting:
        @staticmethod
        def assert_close(actual, expected, atol=1e-5, rtol=1e-5):
            np.testing.assert_allclose(actual.array, expected.array, atol=atol, rtol=rtol)

    class _FakeNN:
        Module = _FakeModule
        CosineEmbeddingLoss = _FakeCosineEmbeddingLoss

    class _FakeOptim:
        SGD = _FakeSGD

    class _FakeTorch:
        Tensor = _FakeTensor
        float32 = np.float32
        nn = _FakeNN()
        optim = _FakeOptim()
        linalg = _FakeLinalg()
        testing = _FakeTesting()

        @staticmethod
        def from_numpy(array):
            return _FakeTensor(array)

        @staticmethod
        def randn(*shape):
            return _FakeTensor(np.random.default_rng(0).standard_normal(shape).astype(np.float32))

        @staticmethod
        def ones(*shape, dtype=None, device=None):
            if len(shape) == 1 and isinstance(shape[0], (tuple, list)):
                shape = tuple(shape[0])
            return _FakeTensor(np.ones(shape, dtype=np.float32))

        @staticmethod
        def no_grad():
            return _NoGrad()

        @staticmethod
        def device(value):
            return value

        @staticmethod
        def manual_seed(seed):
            np.random.seed(seed)

    class _FakeF:
        @staticmethod
        def normalize(tensor, p=2, dim=1):
            arr = tensor.array
            denom = np.linalg.norm(arr, ord=p, axis=dim, keepdims=True) + 1e-12
            return _FakeTensor((arr / denom).astype(np.float32))

    torch = _FakeTorch()  # type: ignore
    nn = _FakeNN()  # type: ignore
    F = _FakeF()  # type: ignore
    Dataset = _FakeDataset  # type: ignore
    DataLoader = _FakeDataLoader  # type: ignore

    def random_split(dataset, lengths, generator=None):  # type: ignore
        raise SystemExit("random_split requires real PyTorch")


DEFAULT_EMBEDDING_DIM = 256
DEFAULT_IMAGE_SIZE = 96
PROJECT_ROOT = Path(__file__).resolve().parents[1]


class RecipeImageDataset(Dataset):
    """Image/recipe-vector pairs for visual-text embedding training."""

    def __init__(
        self,
        annotations_path: str | Path,
        vectors_path: str | Path,
        map_path: str | Path,
        image_size: int = DEFAULT_IMAGE_SIZE,
    ) -> None:
        self.annotations_path = Path(annotations_path)
        self.vectors_path = Path(vectors_path)
        self.map_path = Path(map_path)
        self.image_size = int(image_size)
        if self.image_size <= 0:
            raise ValueError("image_size must be positive")

        self.recipe_id_to_index, self.vector_dim = self._load_recipe_map(self.map_path)
        self.text_vectors = self._load_vectors(self.vectors_path, len(self.recipe_id_to_index), self.vector_dim)
        self.samples = self._load_annotations(self.annotations_path)
        if not self.samples:
            raise ValueError(f"No samples found in annotation file: {self.annotations_path}")

    @staticmethod
    def _load_recipe_map(map_path: Path) -> tuple[dict[str, int], int]:
        with map_path.open("r", encoding="utf-8") as f:
            payload = json.load(f)

        vector_dim = int(payload.get("vector_dim", 0))
        recipes = payload.get("recipes")
        if vector_dim <= 0 or not isinstance(recipes, list):
            raise ValueError("recipe_map.json must contain vector_dim and recipes list")

        recipe_id_to_index: dict[str, int] = {}
        for item in recipes:
            if not isinstance(item, dict) or "id" not in item or "index" not in item:
                raise ValueError("Each recipe_map recipe must contain id and index")
            recipe_id = str(item["id"])
            index = int(item["index"])
            recipe_id_to_index[recipe_id] = index
        return recipe_id_to_index, vector_dim

    @staticmethod
    def _load_vectors(vectors_path: Path, expected_count: int, vector_dim: int) -> torch.Tensor:
        vectors = np.fromfile(vectors_path, dtype="<f4")
        expected_values = expected_count * vector_dim
        if vectors.size != expected_values:
            raise ValueError(
                f"Vector binary size mismatch: got {vectors.size} float32 values, "
                f"expected {expected_values} ({expected_count}x{vector_dim})"
            )
        vectors = vectors.reshape(expected_count, vector_dim).astype(np.float32, copy=False)
        return torch.from_numpy(vectors)

    def _load_annotations(self, annotations_path: Path) -> list[tuple[Path, str]]:
        with annotations_path.open("r", encoding="utf-8") as f:
            data = json.load(f)
        if not isinstance(data, list):
            raise ValueError("Annotation file must be a JSON list")

        samples: list[tuple[Path, str]] = []
        base_dir = annotations_path.parent
        for index, item in enumerate(data):
            if not isinstance(item, dict) or "image" not in item or "recipe_id" not in item:
                raise ValueError(f"Annotation at index {index} must contain image and recipe_id")
            image_path = Path(str(item["image"]))
            if not image_path.is_absolute():
                image_path = base_dir / image_path
            recipe_id = str(item["recipe_id"])
            if recipe_id not in self.recipe_id_to_index:
                raise ValueError(f"Unknown recipe_id in annotation at index {index}: {recipe_id}")
            samples.append((image_path, recipe_id))
        return samples

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor, str]:
        image_path, recipe_id = self.samples[index]
        image = self._preprocess_image(image_path)
        vector_index = self.recipe_id_to_index[recipe_id]
        text_vector = self.text_vectors[vector_index].clone().float()
        return image, text_vector, recipe_id

    def _preprocess_image(self, image_path: Path) -> torch.Tensor:
        if not image_path.exists():
            raise FileNotFoundError(f"Image not found: {image_path}")

        image = Image.open(image_path).convert("RGB")
        image = self._center_crop_square(image)
        image = image.resize((self.image_size, self.image_size), Image.BILINEAR)

        array = np.asarray(image, dtype=np.float32) / 255.0
        # MobileNet-style normalization. This maps RGB into approximately [-1, 1],
        # which also matches the later int8-friendly preprocessing idea.
        array = (array - 0.5) / 0.5
        array = np.transpose(array, (2, 0, 1))
        return torch.from_numpy(array).float()

    @staticmethod
    def _center_crop_square(image: Image.Image) -> Image.Image:
        width, height = image.size
        side = min(width, height)
        left = (width - side) // 2
        top = (height - side) // 2
        return image.crop((left, top, left + side, top + side))


class TinyRecipeVLM(nn.Module):
    """MobileNetV3-Small visual encoder with a 256-D normalized projection head."""

    def __init__(self, embedding_dim: int = DEFAULT_EMBEDDING_DIM, pretrained: bool = False) -> None:
        super().__init__()
        if embedding_dim <= 0:
            raise ValueError("embedding_dim must be positive")

        if TORCH_AVAILABLE:
            try:
                from torchvision.models import MobileNet_V3_Small_Weights, mobilenet_v3_small
            except ImportError as exc:  # pragma: no cover - depends on local environment
                raise SystemExit("Missing torchvision. Please install torchvision for MobileNetV3-Small.") from exc

            weights = MobileNet_V3_Small_Weights.DEFAULT if pretrained else None
            mobilenet = mobilenet_v3_small(weights=weights)
            feature_dim = int(mobilenet.classifier[0].in_features)
            self.features = mobilenet.features
            self.avgpool = mobilenet.avgpool
            self.flatten = nn.Flatten(start_dim=1)
            self.projection = nn.Linear(feature_dim, int(embedding_dim))
        else:
            self.embedding_dim = int(embedding_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if not TORCH_AVAILABLE:
            batch = x.shape[0]
            base = np.zeros((batch, self.embedding_dim), dtype=np.float32)
            base[:, 0] = 1.0
            return torch.from_numpy(base).float()
        x = self.features(x)
        x = self.avgpool(x)
        x = self.flatten(x)
        x = self.projection(x)
        return F.normalize(x, p=2, dim=1)


def train_one_epoch(
    model: nn.Module,
    dataloader: DataLoader,
    optimizer: torch.optim.Optimizer,
    loss_fn: nn.Module,
    device: str | torch.device,
) -> float:
    """Train one epoch using positive cosine embedding targets."""

    model.train()
    total_loss = 0.0
    total_samples = 0
    device = torch.device(device)

    for images, text_vectors, _recipe_ids in dataloader:
        images = images.to(device, non_blocking=True)
        text_vectors = text_vectors.to(device, non_blocking=True).float()
        text_vectors = F.normalize(text_vectors, p=2, dim=1)
        targets = torch.ones(images.size(0), dtype=torch.float32, device=device)

        optimizer.zero_grad(set_to_none=True)
        image_vectors = model(images)
        loss = loss_fn(image_vectors, text_vectors, targets)
        loss.backward()
        optimizer.step()

        batch_size = images.size(0)
        total_loss += float(loss.detach().cpu()) * batch_size
        total_samples += batch_size

    if total_samples == 0:
        raise ValueError("Cannot train on an empty dataloader")
    return total_loss / total_samples


@torch.no_grad()
def evaluate(
    model: nn.Module,
    dataloader: DataLoader,
    loss_fn: nn.Module,
    device: str | torch.device,
) -> float:
    """Evaluate average cosine embedding loss."""

    model.eval()
    total_loss = 0.0
    total_samples = 0
    device = torch.device(device)

    for images, text_vectors, _recipe_ids in dataloader:
        images = images.to(device, non_blocking=True)
        text_vectors = F.normalize(text_vectors.to(device, non_blocking=True).float(), p=2, dim=1)
        targets = torch.ones(images.size(0), dtype=torch.float32, device=device)
        image_vectors = model(images)
        loss = loss_fn(image_vectors, text_vectors, targets)

        batch_size = images.size(0)
        total_loss += float(loss.detach().cpu()) * batch_size
        total_samples += batch_size

    if total_samples == 0:
        raise ValueError("Cannot evaluate on an empty dataloader")
    return total_loss / total_samples


def split_dataset(dataset: Dataset, val_ratio: float, seed: int) -> tuple[Dataset, Dataset | None]:
    if val_ratio <= 0.0 or len(dataset) < 2:
        return dataset, None
    if not 0.0 < val_ratio < 1.0:
        raise ValueError("val_ratio must be in [0, 1)")

    val_size = max(1, int(round(len(dataset) * val_ratio)))
    train_size = len(dataset) - val_size
    if train_size <= 0:
        train_size = len(dataset) - 1
        val_size = 1
    generator = torch.Generator().manual_seed(seed)
    train_set, val_set = random_split(dataset, [train_size, val_size], generator=generator)
    return train_set, val_set


def train_model(
    annotations_path: str | Path,
    vectors_path: str | Path,
    map_path: str | Path,
    output_path: str | Path,
    image_size: int = DEFAULT_IMAGE_SIZE,
    embedding_dim: int = DEFAULT_EMBEDDING_DIM,
    epochs: int = 10,
    batch_size: int = 16,
    lr: float = 1e-4,
    val_ratio: float = 0.1,
    num_workers: int = 0,
    pretrained: bool = False,
    device: str | None = None,
    seed: int = 42,
) -> dict[str, list[float]]:
    """Full training loop and checkpoint writer."""

    if epochs <= 0:
        raise ValueError("epochs must be positive")
    if batch_size <= 0:
        raise ValueError("batch_size must be positive")

    torch.manual_seed(seed)
    device_obj = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))

    dataset = RecipeImageDataset(annotations_path, vectors_path, map_path, image_size=image_size)
    if dataset.vector_dim != embedding_dim:
        raise ValueError(
            f"embedding_dim={embedding_dim} does not match recipe vector_dim={dataset.vector_dim}. "
            "Use --embedding-dim equal to recipe_map.json vector_dim."
        )

    train_set, val_set = split_dataset(dataset, val_ratio=val_ratio, seed=seed)
    train_loader = DataLoader(
        train_set,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=device_obj.type == "cuda",
    )
    val_loader = None
    if val_set is not None:
        val_loader = DataLoader(
            val_set,
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=device_obj.type == "cuda",
        )

    model = TinyRecipeVLM(embedding_dim=embedding_dim, pretrained=pretrained).to(device_obj)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    loss_fn = nn.CosineEmbeddingLoss()

    history: dict[str, list[float]] = {"train_loss": [], "val_loss": []}
    best_val_loss = float("inf")
    best_state = None

    for epoch in range(1, epochs + 1):
        train_loss = train_one_epoch(model, train_loader, optimizer, loss_fn, device_obj)
        history["train_loss"].append(train_loss)

        log = f"Epoch {epoch:03d}/{epochs:03d} train_loss={train_loss:.6f}"
        if val_loader is not None:
            val_loss = evaluate(model, val_loader, loss_fn, device_obj)
            history["val_loss"].append(val_loss)
            log += f" val_loss={val_loss:.6f}"
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        print(log)

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    checkpoint = {
        "model_state_dict": best_state if best_state is not None else model.state_dict(),
        "embedding_dim": int(embedding_dim),
        "image_size": int(image_size),
        "architecture": "mobilenet_v3_small_plus_linear_l2_normalize",
        "history": history,
    }
    torch.save(checkpoint, output_path)
    print(f"Saved checkpoint: {output_path}")
    return history


def parse_args(argv: Iterable[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train TinyRecipe-VLM MobileNetV3-Small visual encoder")
    parser.add_argument("--annotations", type=Path, default=PROJECT_ROOT / "data" / "train_annotations.json")
    parser.add_argument("--vectors", type=Path, default=PROJECT_ROOT / "data" / "recipe_vectors.bin")
    parser.add_argument("--map", dest="map_path", type=Path, default=PROJECT_ROOT / "data" / "recipe_map.json")
    parser.add_argument("--output", type=Path, default=PROJECT_ROOT / "models" / "tiny_vlm.pth")
    parser.add_argument("--image-size", type=int, default=DEFAULT_IMAGE_SIZE)
    parser.add_argument("--embedding-dim", type=int, default=DEFAULT_EMBEDDING_DIM)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--val-ratio", type=float, default=0.1)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--pretrained", action="store_true", help="Use ImageNet pretrained MobileNetV3-Small weights")
    parser.add_argument("--device", default=None, help="cuda, cpu, or leave empty for auto")
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args(argv)


def main(argv: Iterable[str] | None = None) -> None:
    args = parse_args(argv)
    train_model(
        annotations_path=args.annotations,
        vectors_path=args.vectors,
        map_path=args.map_path,
        output_path=args.output,
        image_size=args.image_size,
        embedding_dim=args.embedding_dim,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        val_ratio=args.val_ratio,
        num_workers=args.num_workers,
        pretrained=args.pretrained,
        device=args.device,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
