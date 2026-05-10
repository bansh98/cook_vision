#!/usr/bin/env python3
"""Generate fixed-size recipe text embeddings for TinyRecipe-VLM.

Input:
    data/recipes.json: a JSON list whose items contain at least:
        {"id": "recipe_id", "text": "recipe description"}

Outputs:
    recipe_vectors.bin: little-endian contiguous float32 matrix [N, D]
    recipe_map.json: recipe id/text/index metadata for C++ lookup

Default model:
    BAAI/bge-small-zh-v1.5 (HuggingFace, lightweight Chinese embedding model)

Why 256-D?
    BGE-small outputs 512 dimensions. For the ESP32-S3 side we project/truncate
    to 256 dimensions and L2-normalize, reducing storage and cosine computation.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np



DEFAULT_MODEL_NAME = "BAAI/bge-small-zh-v1.5"
DEFAULT_TARGET_DIM = 256
PROJECT_ROOT = Path(__file__).resolve().parents[1]


@dataclass(frozen=True)
class Recipe:
    """One recipe record loaded from recipes.json."""

    id: str
    text: str


class HuggingFaceTextEncoder:
    """Mean-pooling HuggingFace embedding encoder.

    The class intentionally exposes a small encode_texts() interface so tests can
    inject a fake encoder without downloading a model.
    """

    def __init__(self, model_name: str = DEFAULT_MODEL_NAME, device: str | None = None):
        try:
            import torch
            from transformers import AutoModel, AutoTokenizer
        except ImportError as exc:  # pragma: no cover - depends on local env
            raise SystemExit(
                "Missing dependencies. Please install: pip install torch transformers numpy"
            ) from exc

        self.torch = torch
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModel.from_pretrained(model_name).to(self.device)
        self.model.eval()

    def encode_texts(self, texts: Sequence[str], batch_size: int = 32) -> np.ndarray:
        vectors: list[np.ndarray] = []
        torch = self.torch

        for start in range(0, len(texts), batch_size):
            batch = list(texts[start : start + batch_size])
            encoded = self.tokenizer(
                batch,
                padding=True,
                truncation=True,
                max_length=512,
                return_tensors="pt",
            ).to(self.device)

            with torch.no_grad():
                outputs = self.model(**encoded)
                token_embeddings = outputs.last_hidden_state
                attention_mask = encoded["attention_mask"].unsqueeze(-1).float()
                summed = (token_embeddings * attention_mask).sum(dim=1)
                counts = attention_mask.sum(dim=1).clamp(min=1e-9)
                batch_vectors = summed / counts

            vectors.append(batch_vectors.detach().cpu().numpy().astype(np.float32))

        if not vectors:
            return np.empty((0, 0), dtype=np.float32)
        return np.concatenate(vectors, axis=0).astype(np.float32, copy=False)


def load_recipes(recipes_path: str | Path) -> list[Recipe]:
    """Load and validate recipes.json."""

    path = Path(recipes_path)
    with path.open("r", encoding="utf-8") as f:
        data = json.load(f)

    if not isinstance(data, list):
        raise ValueError("recipes.json must be a JSON list of objects containing id and text")

    recipes: list[Recipe] = []
    seen_ids: set[str] = set()
    for index, item in enumerate(data):
        if not isinstance(item, dict) or "id" not in item or "text" not in item:
            raise ValueError(f"Recipe at index {index} must contain id and text fields")
        recipe_id = str(item["id"]).strip()
        text = str(item["text"]).strip()
        if not recipe_id or not text:
            raise ValueError(f"Recipe at index {index} has empty id or text")
        if recipe_id in seen_ids:
            raise ValueError(f"Duplicate recipe id: {recipe_id}")
        seen_ids.add(recipe_id)
        recipes.append(Recipe(id=recipe_id, text=text))

    if not recipes:
        raise ValueError("recipes.json contains no recipes")
    return recipes


def fit_to_dim(vectors: np.ndarray, target_dim: int = DEFAULT_TARGET_DIM) -> np.ndarray:
    """Trim or zero-pad vectors to target_dim."""

    if target_dim <= 0:
        raise ValueError("target_dim must be positive")
    if vectors.ndim != 2:
        raise ValueError(f"Expected a 2-D embedding matrix, got shape {vectors.shape}")

    vectors = vectors.astype(np.float32, copy=False)
    src_dim = vectors.shape[1]
    if src_dim == target_dim:
        return vectors
    if src_dim > target_dim:
        return vectors[:, :target_dim].astype(np.float32, copy=False)

    padded = np.zeros((vectors.shape[0], target_dim), dtype=np.float32)
    padded[:, :src_dim] = vectors
    return padded


def l2_normalize(vectors: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    """Return row-wise L2-normalized float32 vectors."""

    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    norms = np.maximum(norms, eps)
    return (vectors / norms).astype(np.float32, copy=False)


def save_vectors_bin(vectors: np.ndarray, vectors_path: str | Path) -> None:
    """Save vectors as little-endian contiguous float32 binary data."""

    path = Path(vectors_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    little_endian = np.asarray(vectors, dtype="<f4", order="C")
    little_endian.tofile(path)


def save_recipe_map(recipes: Sequence[Recipe], map_path: str | Path, vector_dim: int) -> None:
    """Save recipe index/id/text metadata."""

    path = Path(map_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "vector_dim": int(vector_dim),
        "count": len(recipes),
        "dtype": "float32",
        "binary_format": "little_endian_contiguous_float32_matrix_NxD",
        "recipes": [
            {"index": index, "id": recipe.id, "text": recipe.text}
            for index, recipe in enumerate(recipes)
        ],
    }
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def generate_recipe_embeddings(
    recipes_path: str | Path,
    vectors_path: str | Path,
    map_path: str | Path,
    encoder: HuggingFaceTextEncoder | object | None = None,
    model_name: str = DEFAULT_MODEL_NAME,
    target_dim: int = DEFAULT_TARGET_DIM,
    batch_size: int = 32,
    device: str | None = None,
) -> np.ndarray:
    """End-to-end generation function used by CLI and tests.

    Returns the normalized [N, target_dim] vector matrix.
    """

    recipes = load_recipes(recipes_path)
    texts = [recipe.text for recipe in recipes]
    encoder = encoder or HuggingFaceTextEncoder(model_name=model_name, device=device)

    raw_vectors = encoder.encode_texts(texts, batch_size=batch_size)
    if raw_vectors.shape[0] != len(recipes):
        raise ValueError(
            f"Encoder returned {raw_vectors.shape[0]} vectors for {len(recipes)} recipes"
        )

    vectors = l2_normalize(fit_to_dim(raw_vectors, target_dim=target_dim))
    save_vectors_bin(vectors, vectors_path)
    save_recipe_map(recipes, map_path, vector_dim=target_dim)
    return vectors


def parse_args(argv: Iterable[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate TinyRecipe-VLM recipe embeddings")
    parser.add_argument("--recipes", type=Path, default=PROJECT_ROOT / "data" / "recipes.json")
    parser.add_argument("--vectors-out", type=Path, default=PROJECT_ROOT / "data" / "recipe_vectors.bin")
    parser.add_argument("--map-out", type=Path, default=PROJECT_ROOT / "data" / "recipe_map.json")
    parser.add_argument("--model", default=DEFAULT_MODEL_NAME)
    parser.add_argument("--target-dim", type=int, default=DEFAULT_TARGET_DIM)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--device", default=None, help="cuda, cpu, or leave empty for auto")
    return parser.parse_args(argv)


def main(argv: Iterable[str] | None = None) -> None:
    args = parse_args(argv)
    vectors = generate_recipe_embeddings(
        recipes_path=args.recipes,
        vectors_path=args.vectors_out,
        map_path=args.map_out,
        model_name=args.model,
        target_dim=args.target_dim,
        batch_size=args.batch_size,
        device=args.device,
    )
    print(
        f"Generated {vectors.shape[0]} recipe vectors with dim={vectors.shape[1]}\n"
        f"Vectors: {args.vectors_out}\n"
        f"Map: {args.map_out}"
    )


if __name__ == "__main__":
    main()
