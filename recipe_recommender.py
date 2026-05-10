#!/usr/bin/env python3
"""Run local TinyRecipe-VLM ingredient recognition and recipe recommendation.

Examples:
    python test_recipe_recommender.py --image data/ingredient_images/ingredient_0000_鸡蛋_00.jpg
    python test_recipe_recommender.py --image path/to/photo.jpg --top-ingredients 8 --top-recipes 5
    python test_recipe_recommender.py --manual-ingredients 鸡蛋 番茄
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
import re
import sys
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parent

DEFAULT_CHECKPOINT = PROJECT_ROOT / "models" / "core_ingredient_detector.pth"
DEFAULT_TFLITE = PROJECT_ROOT / "models" / "core_ingredient_detector_int8.tflite"
DEFAULT_VOCAB = PROJECT_ROOT / "data" / "core_ingredient_vocab.json"
DEFAULT_LABELS = PROJECT_ROOT / "data" / "recipe_ingredient_labels.json"
DEFAULT_RECIPES = PROJECT_ROOT / "data" / "recipes.json"
DEFAULT_CORE_RECIPE_TABLE = PROJECT_ROOT / "data" / "core_recipe_table.json"
DEFAULT_TRAIN_MODULE = PROJECT_ROOT / "cloud_training" / "2_2_train_ingredient_detector.py"


def load_json(path: str | Path) -> Any:
    with Path(path).open("r", encoding="utf-8") as f:
        return json.load(f)


def center_crop_square(image: Image.Image) -> Image.Image:
    width, height = image.size
    side = min(width, height)
    left = (width - side) // 2
    top = (height - side) // 2
    return image.crop((left, top, left + side, top + side))


def preprocess_image(image_path: str | Path, image_size: int) -> np.ndarray:
    image = Image.open(image_path).convert("RGB")
    image = center_crop_square(image)
    image = image.resize((image_size, image_size), Image.BILINEAR)
    array = np.asarray(image, dtype=np.float32) / 255.0
    array = (array - 0.5) / 0.5
    return array


def sigmoid(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=np.float32)
    return 1.0 / (1.0 + np.exp(-values))


def load_ingredient_names(vocab_path: str | Path) -> list[str]:
    payload = load_json(vocab_path)
    ingredients = payload.get("ingredients")
    if not isinstance(ingredients, list):
        raise ValueError(f"{vocab_path} must contain an ingredients list")
    indexed: list[tuple[int, str]] = []
    for item in ingredients:
        if not isinstance(item, dict) or "index" not in item or "name" not in item:
            raise ValueError("Each ingredient entry must contain index and name")
        indexed.append((int(item["index"]), str(item["name"])))
    indexed.sort(key=lambda item: item[0])
    return [name for _index, name in indexed]


def load_recipe_lookup(recipes_path: str | Path) -> dict[str, dict[str, str]]:
    recipes = load_json(recipes_path)
    if not isinstance(recipes, list):
        raise ValueError(f"{recipes_path} must be a JSON list")
    lookup: dict[str, dict[str, str]] = {}
    for item in recipes:
        if not isinstance(item, dict) or "id" not in item:
            continue
        recipe_id = str(item["id"])
        lookup[recipe_id] = {
            "name": str(item.get("name") or recipe_id),
            "text": str(item.get("text") or ""),
        }
    return lookup


def load_train_module(module_path: str | Path = DEFAULT_TRAIN_MODULE):
    spec = importlib.util.spec_from_file_location("tinyrecipe_ingredient_detector", module_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot import model definition from {module_path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def predict_with_pytorch(
        image_path: str | Path,
        checkpoint_path: str | Path,
        vocab_path: str | Path,
        image_size: int | None,
) -> tuple[np.ndarray, list[str], str, int]:
    try:
        import torch
    except ImportError as exc:
        raise SystemExit("PyTorch is not installed. Use --backend tflite or install torch/torchvision.") from exc

    module = load_train_module()
    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    names = [str(name) for name in checkpoint.get("ingredient_names") or load_ingredient_names(vocab_path)]
    size = int(image_size or checkpoint.get("image_size") or 96)
    num_classes = int(checkpoint.get("num_classes") or len(names))

    model = module.TinyIngredientDetector(num_classes=num_classes, pretrained=False)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    array = preprocess_image(image_path, size)
    tensor = torch.from_numpy(np.transpose(array, (2, 0, 1))).unsqueeze(0).float()
    with torch.no_grad():
        logits = model(tensor).detach().cpu().numpy()[0]
    probs = sigmoid(logits)
    return probs, names, "pytorch", size


def _load_tflite_interpreter(model_path: str | Path):
    try:
        from tflite_runtime.interpreter import Interpreter

        return Interpreter(model_path=str(model_path))
    except ImportError:
        try:
            import tensorflow as tf

            return tf.lite.Interpreter(model_path=str(model_path))
        except ImportError as exc:
            raise SystemExit(
                "TFLite inference needs either tflite-runtime or tensorflow. "
                "Install one of them, or use --backend torch."
            ) from exc


def _quantize_if_needed(array: np.ndarray, quantization: tuple[float, int]) -> np.ndarray:
    scale, zero_point = quantization
    if not scale:
        return array.astype(np.float32)
    quantized = np.round(array / scale + zero_point)
    return np.clip(quantized, -128, 127).astype(np.int8)


def _dequantize_if_needed(array: np.ndarray, quantization: tuple[float, int]) -> np.ndarray:
    scale, zero_point = quantization
    if not scale:
        return array.astype(np.float32)
    return (array.astype(np.float32) - float(zero_point)) * float(scale)


def predict_with_tflite(
        image_path: str | Path,
        model_path: str | Path,
        vocab_path: str | Path,
        image_size: int | None,
) -> tuple[np.ndarray, list[str], str, int]:
    interpreter = _load_tflite_interpreter(model_path)
    interpreter.allocate_tensors()
    input_detail = interpreter.get_input_details()[0]
    output_detail = interpreter.get_output_details()[0]

    shape = [int(x) for x in input_detail["shape"]]
    if len(shape) != 4:
        raise ValueError(f"Expected 4-D image input, got shape {shape}")
    channels_first = shape[1] == 3
    inferred_size = shape[2] if channels_first else shape[1]
    size = int(image_size or inferred_size or 96)

    array = preprocess_image(image_path, size)
    if channels_first:
        array = np.transpose(array, (2, 0, 1))
    batched = np.expand_dims(array, axis=0)
    batched = _quantize_if_needed(batched, input_detail.get("quantization", (0.0, 0)))
    interpreter.set_tensor(input_detail["index"], batched)
    interpreter.invoke()
    logits = interpreter.get_tensor(output_detail["index"])[0]
    logits = _dequantize_if_needed(logits, output_detail.get("quantization", (0.0, 0)))
    names = load_ingredient_names(vocab_path)
    return sigmoid(logits), names, "tflite", size


def choose_backend(args: argparse.Namespace) -> str:
    if args.backend != "auto":
        return args.backend
    if args.checkpoint.exists():
        return "torch"
    if args.tflite.exists():
        return "tflite"
    if args.checkpoint == DEFAULT_CHECKPOINT:
        raise FileNotFoundError(
            f"Core model not found: {args.checkpoint}\n"
            "Train it first with:\n"
            "python cloud_training\\2_2_train_ingredient_detector.py "
            "--annotations data\\core_ingredient_train_annotations.json "
            "--vocab data\\core_ingredient_vocab.json "
            "--output models\\core_ingredient_detector.pth "
            "--epochs 3 --batch-size 32 --pretrained"
        )
    raise FileNotFoundError(f"No model found: {args.checkpoint} or {args.tflite}")


def select_ingredients(
        probs: np.ndarray,
        ingredient_names: Sequence[str],
        top_k: int,
        threshold: float,
        min_keep: int = 1,
        relative_keep: float = 0.65,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    order = np.argsort(-probs)
    predictions: list[dict[str, Any]] = []
    for index in order[: max(1, int(top_k))]:
        if index >= len(ingredient_names):
            continue
        predictions.append(
            {
                "name": str(ingredient_names[index]),
                "probability": float(probs[index]),
                "index": int(index),
            }
        )
    selected = [item for item in predictions if item["probability"] >= threshold]
    if len(selected) < min_keep:
        selected = predictions[: min(min_keep, len(predictions))]
    if selected:
        best = selected[0]["probability"]
        selected = [
            item
            for item in selected
            if item["probability"] >= threshold or item["probability"] >= best * relative_keep
        ]
    return selected, predictions


def rank_recipes(
        detected: Sequence[dict[str, Any]],
        labels_path: str | Path,
        top_k: int,
) -> list[dict[str, Any]]:
    recipe_labels = load_json(labels_path)
    if not isinstance(recipe_labels, dict):
        raise ValueError(f"{labels_path} must map recipe_id to ingredient labels")

    probabilities = {str(item["name"]): float(item.get("probability", 1.0)) for item in detected}
    detected_names = set(probabilities)
    ranked: list[dict[str, Any]] = []
    for recipe_id, labels in recipe_labels.items():
        if not isinstance(labels, list) or not labels:
            continue
        label_names = [str(name) for name in labels]
        matched = [name for name in label_names if name in detected_names]
        if not matched:
            continue
        recall = len(matched) / len(label_names)
        confidence = sum(probabilities[name] for name in matched) / len(matched)
        score = recall * (0.65 + 0.35 * confidence)
        ranked.append(
            {
                "recipe_id": str(recipe_id),
                "score": float(score),
                "recall": float(recall),
                "matched_ingredients": matched,
                "missing_count": len(label_names) - len(matched),
            }
        )
    ranked.sort(key=lambda item: (-item["score"], item["missing_count"], item["recipe_id"]))
    return ranked[: max(0, int(top_k))]


def rank_core_recipes(
        detected: Sequence[dict[str, Any]],
        recipe_table_path: str | Path,
        top_k: int,
) -> list[dict[str, Any]]:
    table = load_json(recipe_table_path)
    classes = [str(name) for name in table.get("classes", [])]
    recipes = table.get("recipes", [])
    if not isinstance(recipes, list):
        raise ValueError(f"{recipe_table_path} must contain a recipes list")

    index_by_name = {name: index for index, name in enumerate(classes)}
    probabilities = {str(item["name"]): float(item.get("probability", 1.0)) for item in detected}
    detected_indices = [index_by_name[name] for name in probabilities if name in index_by_name]
    detected_mask = 0
    for index in detected_indices:
        detected_mask |= 1 << index

    ranked: list[dict[str, Any]] = []
    for recipe in recipes:
        if not isinstance(recipe, dict):
            continue
        recipe_mask = int(recipe.get("core_mask", 0))
        matched_mask = detected_mask & recipe_mask
        matched_indices = [index for index in range(len(classes)) if matched_mask & (1 << index)]
        if not matched_indices:
            continue
        detected_count = max(1, len(detected_indices))
        recipe_core_count = max(1, int(recipe_mask.bit_count()))
        recall = len(matched_indices) / recipe_core_count
        confidence_values = [probabilities.get(classes[index], 1.0) for index in matched_indices]
        confidence = sum(confidence_values) / len(confidence_values)
        precision = len(matched_indices) / detected_count
        score = precision * 0.55 + recall * 0.30 + confidence * 0.15
        ranked.append(
            {
                "recipe_id": str(recipe.get("recipe_id")),
                "name": str(recipe.get("name") or recipe.get("recipe_id")),
                "score": float(score),
                "recall": float(recall),
                "matched_ingredients": [classes[index] for index in matched_indices],
                "missing_count": recipe_core_count - len(matched_indices),
            }
        )
    ranked.sort(key=lambda item: (-item["score"], item["missing_count"], item["recipe_id"]))
    return ranked[: max(0, int(top_k))]


def first_steps(recipe_text: str, limit: int = 3) -> list[str]:
    lines = [line.strip() for line in recipe_text.splitlines() if line.strip()]
    steps: list[str] = []
    for line in lines:
        if re.match(r"^\d+[.、]", line):
            steps.append(line)
        if len(steps) >= limit:
            break
    return steps


def print_results(
        detected: Sequence[dict[str, Any]],
        predictions: Sequence[dict[str, Any]],
        rankings: Sequence[dict[str, Any]],
        recipes: dict[str, dict[str, str]],
        backend: str,
        image_size: int | None,
        threshold: float,
) -> None:
    print(f"\nBackend: {backend}")
    if image_size:
        print(f"Image size: {image_size}x{image_size}")
    print(f"Threshold: {threshold:.3f}")

    print("\nTop model predictions:")
    if not predictions:
        print("  No prediction available.")
    for item in predictions:
        marker = "*" if item["probability"] >= threshold else " "
        print(f" {marker} {item['name']}  prob={item['probability']:.3f}  index={item['index']}")

    print("\nIngredients used for recommendation:")
    if not detected:
        print("  No ingredient passed the threshold. Lower --threshold only if you want exploratory matches.")
    for item in detected:
        print(f"  {item['name']}  prob={item['probability']:.3f}  index={item['index']}")

    print("\nRecommended recipes:")
    if not rankings:
        print("  No recipe matched the detected ingredients.")
        return
    for rank, item in enumerate(rankings, start=1):
        recipe = recipes.get(str(item["recipe_id"]), {})
        title = item.get("name") or recipe.get("name") or item["recipe_id"]
        matched = ", ".join(item["matched_ingredients"])
        print(f"\n{rank}. {title} ({item['recipe_id']})")
        print(f"   score={item['score']:.3f}, matched={matched}, missing_count={item['missing_count']}")
        for step in first_steps(recipe.get("text", ""), limit=2):
            print(f"   {step}")


def positive_probability(value: str) -> float:
    probability = float(value)
    if not math.isfinite(probability) or probability < 0.0 or probability > 1.0:
        raise argparse.ArgumentTypeError("probability must be between 0 and 1")
    return probability


def parse_args(argv: Iterable[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Test local food recognition and recipe recommendation.")

    # 💡 你的测试图片默认路径在这里
    parser.add_argument(
        "--image",
        type=Path,
        default=Path(r"E:\aaaschool\cookbook\camera\TinyRecipe-VLM\测试图片.png"),
        help="Path to a food/ingredient image."
    )

    parser.add_argument(
        "--manual-ingredients",
        nargs="+",
        help="Skip model inference and recommend from these ingredient names.",
    )
    parser.add_argument("--backend", choices=["auto", "torch", "tflite"], default="auto")
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--tflite", type=Path, default=DEFAULT_TFLITE)
    parser.add_argument("--vocab", type=Path, default=DEFAULT_VOCAB)
    parser.add_argument("--recipe-labels", type=Path, default=DEFAULT_LABELS)
    parser.add_argument("--core-recipe-table", type=Path, default=DEFAULT_CORE_RECIPE_TABLE)
    parser.add_argument("--recipes", type=Path, default=DEFAULT_RECIPES)
    parser.add_argument("--image-size", type=int, default=None)
    parser.add_argument("--top-ingredients", type=int, default=8)
    parser.add_argument("--top-recipes", type=int, default=5)
    parser.add_argument("--threshold", type=positive_probability, default=0.25)
    parser.add_argument("--min-keep", type=int, default=1, help="Always keep at least this many top predictions.")
    parser.add_argument("--relative-keep", type=float, default=0.65, help="Keep extra predictions near the best score.")
    parser.add_argument(
        "--recommend-mode",
        choices=["auto", "core", "legacy"],
        default="auto",
        help="core uses the embedded bitmask recipe table; legacy uses full recipe_ingredient_labels.json.",
    )
    return parser.parse_args(argv)


def main(argv: Iterable[str] | None = None) -> int:
    args = parse_args(argv)
    if not args.image and not args.manual_ingredients:
        raise SystemExit("Please provide --image path/to/photo.jpg or --manual-ingredients 食材1 食材2")

    recipes = load_recipe_lookup(args.recipes)
    if args.manual_ingredients:
        detected = [
            {"name": str(name), "probability": 1.0, "index": -1}
            for name in args.manual_ingredients
        ]
        if args.recommend_mode in {"auto", "core"} and args.core_recipe_table.exists():
            rankings = rank_core_recipes(detected, args.core_recipe_table, args.top_recipes)
        else:
            rankings = rank_recipes(detected, args.recipe_labels, args.top_recipes)
        print_results(detected, detected, rankings, recipes, "manual", None, args.threshold)
        return 0

    backend = choose_backend(args)
    if backend == "torch":
        probs, names, backend_name, size = predict_with_pytorch(args.image, args.checkpoint, args.vocab,
                                                                args.image_size)
    else:
        probs, names, backend_name, size = predict_with_tflite(args.image, args.tflite, args.vocab, args.image_size)

    detected, predictions = select_ingredients(
        probs,
        names,
        args.top_ingredients,
        args.threshold,
        min_keep=max(0, args.min_keep),
        relative_keep=float(args.relative_keep),
    )
    if args.recommend_mode in {"auto", "core"} and args.core_recipe_table.exists():
        rankings = rank_core_recipes(detected, args.core_recipe_table, args.top_recipes)
    else:
        rankings = rank_recipes(detected, args.recipe_labels, args.top_recipes)
    print_results(detected, predictions, rankings, recipes, backend_name, size, args.threshold)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
