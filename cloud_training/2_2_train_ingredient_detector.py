#!/usr/bin/env python3
"""Train a tiny multi-label ingredient detector for TinyRecipe-VLM.

This is the first-stage visual model for the embedded recommendation pipeline:
1. Detect visible raw ingredients from a camera image.
2. Rank candidate recipes by ingredient overlap.
3. Optionally run the 256-D recipe-vector VLM matching stage on the narrowed set.

The real training path uses PyTorch + torchvision MobileNetV2.  A tiny
NumPy fallback is included only so lightweight unit tests can run in environments
where PyTorch is not installed; real training still requires torch/torchvision.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Iterable, Iterator, Sequence

import numpy as np
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_IMAGE_SIZE = 96

try:  # pragma: no cover - exercised in real training environments
    import torch  # type: ignore
    from torch import nn  # type: ignore
    import torch.nn.functional as F  # type: ignore
    from torch.utils.data import DataLoader, Dataset, random_split  # type: ignore
    TORCH_AVAILABLE = True
except ImportError:  # pragma: no cover - unit-test fallback for this WSL env
    TORCH_AVAILABLE = False

    class _FakeTensor:
        def __init__(self, array, requires_grad: bool = False):
            self.array = np.asarray(array, dtype=np.float32)
            self.requires_grad = requires_grad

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

        def min(self):
            return _FakeTensor(np.array(self.array.min(), dtype=np.float32))

        def max(self):
            return _FakeTensor(np.array(self.array.max(), dtype=np.float32))

        def item(self):
            return float(self.array)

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

        def __float__(self):
            return float(self.array)

        def __array__(self, dtype=None):
            return self.array.astype(dtype) if dtype else self.array

    class _NoGrad:
        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc, tb):
            return False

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

    class _FakeBCEWithLogitsLoss(_FakeModule):
        def forward(self, logits, targets):
            x = logits.array
            y = targets.array
            loss = np.maximum(x, 0) - x * y + np.log1p(np.exp(-np.abs(x)))
            return _FakeTensor(np.array(loss.mean(), dtype=np.float32))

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
                images, labels, names = zip(*batch)
                yield _FakeTensor(np.stack([x.array for x in images], axis=0)), _FakeTensor(
                    np.stack([y.array for y in labels], axis=0)
                ), list(names)

        def __len__(self):
            return int(math.ceil(len(self.dataset) / max(1, self.batch_size)))

    class _FakeNN:
        Module = _FakeModule
        BCEWithLogitsLoss = _FakeBCEWithLogitsLoss

    class _FakeOptim:
        SGD = _FakeSGD

    class _FakeTorch:
        Tensor = _FakeTensor
        float32 = np.float32
        nn = _FakeNN()
        optim = _FakeOptim()

        @staticmethod
        def from_numpy(array):
            return _FakeTensor(array)

        @staticmethod
        def tensor(array, dtype=None):
            return _FakeTensor(np.asarray(array, dtype=np.float32 if dtype is None else dtype))

        @staticmethod
        def randn(*shape):
            return _FakeTensor(np.random.default_rng(0).standard_normal(shape).astype(np.float32))

        @staticmethod
        def zeros(*shape, dtype=None, device=None):
            return _FakeTensor(np.zeros(shape, dtype=np.float32))

        @staticmethod
        def no_grad():
            return _NoGrad()

        @staticmethod
        def device(value):
            return value

        @staticmethod
        def manual_seed(seed):
            np.random.seed(seed)

    torch = _FakeTorch()  # type: ignore
    nn = _FakeNN()  # type: ignore
    Dataset = _FakeDataset  # type: ignore
    DataLoader = _FakeDataLoader  # type: ignore


def _center_crop_square(image: Image.Image) -> Image.Image:
    width, height = image.size
    side = min(width, height)
    left = (width - side) // 2
    top = (height - side) // 2
    return image.crop((left, top, left + side, top + side))


def preprocess_image_to_tensor(image_path: str | Path, image_size: int = DEFAULT_IMAGE_SIZE):
    if image_size <= 0:
        raise ValueError("image_size must be positive")
    path = Path(image_path)
    if not path.exists():
        raise FileNotFoundError(f"Image not found: {path}")
    image = Image.open(path).convert("RGB")
    image = _center_crop_square(image)
    image = image.resize((image_size, image_size), Image.BILINEAR)
    array = np.asarray(image, dtype=np.float32) / 255.0
    array = (array - 0.5) / 0.5
    array = np.transpose(array, (2, 0, 1)).astype(np.float32, copy=False)
    return torch.from_numpy(array).float()


def load_ingredient_vocab(vocab_path: str | Path) -> tuple[list[str], dict[str, int]]:
    with Path(vocab_path).open("r", encoding="utf-8") as f:
        payload = json.load(f)
    ingredients = payload.get("ingredients")
    if not isinstance(ingredients, list):
        raise ValueError("ingredient_vocab.json must contain an ingredients list")

    indexed: list[tuple[int, str]] = []
    for item in ingredients:
        if not isinstance(item, dict) or "index" not in item or "name" not in item:
            raise ValueError("Each ingredient must contain index and name")
        indexed.append((int(item["index"]), str(item["name"])))
    indexed.sort(key=lambda x: x[0])
    names = [name for _idx, name in indexed]
    name_to_index = {name: i for i, name in enumerate(names)}
    return names, name_to_index


class IngredientImageDataset(Dataset):
    """Single/multi-label ingredient image dataset.

    Annotation rows may contain either:
    - {"image": ..., "ingredient": "黄瓜", "ingredient_index": 0}
    - {"image": ..., "ingredients": ["黄瓜", "鸡蛋"]}
    """

    def __init__(self, annotations_path: str | Path, vocab_path: str | Path, image_size: int = DEFAULT_IMAGE_SIZE) -> None:
        self.annotations_path = Path(annotations_path)
        self.vocab_path = Path(vocab_path)
        self.image_size = int(image_size)
        self.ingredient_names, self.name_to_index = load_ingredient_vocab(self.vocab_path)
        self.num_classes = len(self.ingredient_names)
        self.samples = self._load_annotations(self.annotations_path)
        if not self.samples:
            raise ValueError(f"No samples found in annotation file: {self.annotations_path}")

    def _load_annotations(self, annotations_path: Path) -> list[dict[str, object]]:
        with annotations_path.open("r", encoding="utf-8") as f:
            data = json.load(f)
        if not isinstance(data, list):
            raise ValueError("Annotation file must be a JSON list")
        return data

    def __len__(self) -> int:
        return len(self.samples)

    def _label_indices_from_item(self, item: dict[str, object]) -> list[int]:
        if "ingredient_indices" in item:
            values = item["ingredient_indices"]
            if not isinstance(values, Sequence) or isinstance(values, (str, bytes)):
                raise ValueError("ingredient_indices must be a list of indices")
            return [int(index) for index in values]
        if "ingredients" in item:
            values = item["ingredients"]
            if not isinstance(values, Sequence) or isinstance(values, (str, bytes)):
                raise ValueError("ingredients must be a list of names")
            return [self.name_to_index[str(name)] for name in values]
        if "ingredient_index" in item:
            return [int(item["ingredient_index"])]
        if "ingredient" in item:
            return [self.name_to_index[str(item["ingredient"])]]
        raise ValueError("Annotation item must contain ingredient, ingredient_index, or ingredients")

    def __getitem__(self, index: int):
        item = self.samples[index]
        if not isinstance(item, dict) or "image" not in item:
            raise ValueError(f"Annotation at index {index} must contain image")
        image_path = Path(str(item["image"]))
        if not image_path.is_absolute():
            image_path = self.annotations_path.parent / image_path

        image_tensor = preprocess_image_to_tensor(image_path, self.image_size)
        label = np.zeros(self.num_classes, dtype=np.float32)
        indices = self._label_indices_from_item(item)
        for label_index in indices:
            if label_index < 0 or label_index >= self.num_classes:
                raise ValueError(f"ingredient_index out of range: {label_index}")
            label[label_index] = 1.0
        label_tensor = torch.from_numpy(label).float()
        first_name = str(item.get("ingredient", self.ingredient_names[indices[0]]))
        return image_tensor, label_tensor, first_name


class TinyIngredientDetector(nn.Module):
    """MobileNetV2 based multi-label ingredient classifier.

    MobileNetV2 is intentionally used instead of MobileNetV3 because its
    exported TFLite graph relies on simpler TFLite Micro friendly ops such as
    CONV_2D, DEPTHWISE_CONV_2D, ADD, RELU6, pooling, and fully connected.
    """

    def __init__(self, num_classes: int, pretrained: bool = False) -> None:
        super().__init__()
        if num_classes <= 0:
            raise ValueError("num_classes must be positive")
        self.num_classes = int(num_classes)

        if TORCH_AVAILABLE:  # pragma: no cover - depends on training env
            try:
                from torchvision.models import MobileNet_V2_Weights, mobilenet_v2
            except ImportError as exc:
                raise SystemExit("Missing torchvision. Please install torchvision for MobileNetV2.") from exc
            weights = MobileNet_V2_Weights.DEFAULT if pretrained else None
            mobilenet = mobilenet_v2(weights=weights)
            in_features = int(mobilenet.classifier[1].in_features)
            self.features = mobilenet.features
            self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
            self.flatten = nn.Flatten(start_dim=1)
            self.classifier = nn.Linear(in_features, self.num_classes)
        else:
            self.weight = _FakeParameter(np.zeros((self.num_classes,), dtype=np.float32))

    def forward(self, x):
        if TORCH_AVAILABLE:  # pragma: no cover - depends on training env
            x = self.features(x)
            x = self.avgpool(x)
            x = self.flatten(x)
            return self.classifier(x)
        batch = x.shape[0]
        return _FakeTensor(np.zeros((batch, self.num_classes), dtype=np.float32))


def _move_to_device(tensor, device):
    return tensor.to(device, non_blocking=True) if hasattr(tensor, "to") else tensor


def train_one_epoch(model, dataloader, optimizer, loss_fn, device="cpu") -> float:
    model.train()
    total_loss = 0.0
    total_samples = 0
    device_obj = torch.device(device) if TORCH_AVAILABLE else device

    for images, labels, _names in dataloader:
        images = _move_to_device(images, device_obj)
        labels = _move_to_device(labels, device_obj).float()
        optimizer.zero_grad(set_to_none=True)
        logits = model(images)
        loss = loss_fn(logits, labels)
        loss.backward()
        optimizer.step()
        batch_size = images.size(0) if hasattr(images, "size") else images.shape[0]
        total_loss += float(loss.detach().cpu() if hasattr(loss, "detach") else loss) * batch_size
        total_samples += int(batch_size)

    if total_samples == 0:
        raise ValueError("Cannot train on an empty dataloader")
    return total_loss / total_samples


@torch.no_grad() if TORCH_AVAILABLE else (lambda fn: fn)
def evaluate(model, dataloader, loss_fn, device="cpu") -> float:
    model.eval()
    total_loss = 0.0
    total_samples = 0
    device_obj = torch.device(device) if TORCH_AVAILABLE else device
    for images, labels, _names in dataloader:
        images = _move_to_device(images, device_obj)
        labels = _move_to_device(labels, device_obj).float()
        logits = model(images)
        loss = loss_fn(logits, labels)
        batch_size = images.size(0) if hasattr(images, "size") else images.shape[0]
        total_loss += float(loss.detach().cpu() if hasattr(loss, "detach") else loss) * batch_size
        total_samples += int(batch_size)
    if total_samples == 0:
        raise ValueError("Cannot evaluate on an empty dataloader")
    return total_loss / total_samples


def rank_recipes_by_detected_ingredients(
    detected_ingredients: Sequence[str], recipe_labels_path: str | Path, top_k: int = 5
) -> list[dict[str, object]]:
    """Rank recipes by overlap with detected ingredients using recall-style score."""

    detected = set(map(str, detected_ingredients))
    with Path(recipe_labels_path).open("r", encoding="utf-8") as f:
        recipe_labels = json.load(f)
    if not isinstance(recipe_labels, dict):
        raise ValueError("recipe_ingredient_labels.json must be an object mapping recipe_id to labels")

    ranked: list[dict[str, object]] = []
    for recipe_id, labels in recipe_labels.items():
        if not isinstance(labels, list) or not labels:
            continue
        ordered_matches = [str(name) for name in labels if str(name) in detected]
        if not ordered_matches:
            continue
        score = len(ordered_matches) / len(labels)
        ranked.append(
            {
                "recipe_id": str(recipe_id),
                "score": round(float(score), 6),
                "matched_ingredients": ordered_matches,
            }
        )
    ranked.sort(key=lambda item: (-float(item["score"]), str(item["recipe_id"])))
    return ranked[: max(0, int(top_k))]


def train_model(
    annotations_path: str | Path,
    vocab_path: str | Path,
    output_path: str | Path,
    image_size: int = DEFAULT_IMAGE_SIZE,
    epochs: int = 10,
    batch_size: int = 16,
    lr: float = 1e-4,
    pretrained: bool = False,
    device: str | None = None,
) -> dict[str, list[float]]:
    if not TORCH_AVAILABLE:
        raise SystemExit("Real training requires PyTorch and torchvision. Install them in your Windows Conda environment.")
    if epochs <= 0 or batch_size <= 0:
        raise ValueError("epochs and batch_size must be positive")

    dataset = IngredientImageDataset(annotations_path, vocab_path, image_size=image_size)
    device_obj = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True, num_workers=0, pin_memory=device_obj.type == "cuda")
    model = TinyIngredientDetector(num_classes=dataset.num_classes, pretrained=pretrained).to(device_obj)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    loss_fn = nn.BCEWithLogitsLoss()
    history = {"train_loss": []}
    for epoch in range(1, epochs + 1):
        train_loss = train_one_epoch(model, dataloader, optimizer, loss_fn, device_obj)
        history["train_loss"].append(train_loss)
        print(f"Epoch {epoch:03d}/{epochs:03d} train_loss={train_loss:.6f}")

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "num_classes": dataset.num_classes,
            "ingredient_names": dataset.ingredient_names,
            "image_size": int(image_size),
            "architecture": "mobilenet_v2_multilabel_ingredient_detector",
            "history": history,
        },
        output_path,
    )
    print(f"Saved ingredient detector checkpoint: {output_path}")
    return history


def parse_args(argv: Iterable[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train a TinyRecipe-VLM ingredient detector")
    parser.add_argument("--annotations", type=Path, default=PROJECT_ROOT / "data" / "core_ingredient_train_annotations.json")
    parser.add_argument("--vocab", type=Path, default=PROJECT_ROOT / "data" / "core_ingredient_vocab.json")
    parser.add_argument("--output", type=Path, default=PROJECT_ROOT / "models" / "core_ingredient_detector.pth")
    parser.add_argument("--image-size", type=int, default=DEFAULT_IMAGE_SIZE)
    # ===== 已为你更新的最佳训练参数 =====
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--pretrained", action="store_true", default=True)
    parser.add_argument("--device", default="cuda")
    # ====================================
    return parser.parse_args(argv)


def main(argv: Iterable[str] | None = None) -> None:
    args = parse_args(argv)
    train_model(
        annotations_path=args.annotations,
        vocab_path=args.vocab,
        output_path=args.output,
        image_size=args.image_size,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        pretrained=args.pretrained,
        device=args.device,
    )


if __name__ == "__main__":
    main()
