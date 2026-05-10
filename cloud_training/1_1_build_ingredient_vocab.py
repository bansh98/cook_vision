#!/usr/bin/env python3
"""Build ingredient vocabulary and recipe-label maps for TinyRecipe-VLM stage-1 detection.

This script parses recipes.json and extracts visible food ingredients from the
"主料" and "辅料" sections only. Seasonings from "调味料/调料" are intentionally
excluded because the ESP32-S3 camera should first recognize major visual raw
ingredients, then use recipe text/embedding matching for final recommendation.
"""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Iterable

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SECTION_MAIN = {"主料", "主材料", "主要食材", "材料"}
SECTION_AUX = {"辅料", "配料", "辅助材料"}
SECTION_STOP = {"调味料", "调料", "调味", "操作方法", "制作方法", "做法", "步骤", "注意事项"}
AMOUNT_RE = re.compile(
    r"(?:\s*[\[（(【].*?[\]）)】]\s*$)|(?:\s+\d[\d./\-~～]*\s*(?:g|克|kg|千克|ml|毫升|个|只|根|片|瓣|勺|匙|条|斤|两|朵|颗|粒|段|块|张|把|杯).*$)",
    re.IGNORECASE,
)
PUNCT_SPLIT_RE = re.compile(r"[、,，;；]")
NOISE_RE = re.compile(r"^\s*(?:\d+[.、)]\s*)?")


def normalize_ingredient_name(value: str) -> str:
    """Return a clean ingredient name without amount/notes/punctuation."""

    name = str(value or "").strip()
    name = NOISE_RE.sub("", name)
    name = AMOUNT_RE.sub("", name).strip()
    name = re.split(r"\s+", name, maxsplit=1)[0].strip()
    name = name.strip("：:，,。.;；、[]【】()（） ")
    return name


def _section_name(line: str) -> str:
    cleaned = line.strip().strip("：:")
    return cleaned


def extract_ingredients_from_recipe_text(text: str) -> list[str]:
    """Extract ordered unique ingredients from 主料/辅料 sections of one recipe."""

    ingredients: list[str] = []
    seen: set[str] = set()
    active = False
    for raw_line in str(text or "").splitlines():
        line = raw_line.strip()
        if not line:
            continue
        section = _section_name(line)
        if section in SECTION_MAIN or section in SECTION_AUX:
            active = True
            continue
        if section in SECTION_STOP:
            active = False
            continue
        if not active:
            continue

        # Some generated recipes put several items on one line.
        for part in PUNCT_SPLIT_RE.split(line):
            name = normalize_ingredient_name(part)
            if name and name not in seen:
                seen.add(name)
                ingredients.append(name)
    return ingredients


def load_recipes(recipes_path: str | Path) -> list[dict[str, str]]:
    path = Path(recipes_path)
    with path.open("r", encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, list):
        raise ValueError("recipes.json must be a JSON list")
    recipes: list[dict[str, str]] = []
    for i, item in enumerate(data):
        if not isinstance(item, dict) or "id" not in item or "text" not in item:
            raise ValueError(f"Recipe at index {i} must contain id and text")
        recipes.append({"id": str(item["id"]), "text": str(item["text"])})
    return recipes


def build_ingredient_vocab(
    recipes_path: str | Path,
    vocab_path: str | Path,
    labels_path: str | Path,
    min_count: int = 1,
) -> dict[str, object]:
    """Build ingredient_vocab.json and recipe_ingredient_labels.json."""

    if min_count <= 0:
        raise ValueError("min_count must be positive")

    recipes = load_recipes(recipes_path)
    counter: Counter[str] = Counter()
    ingredient_to_recipes: dict[str, list[str]] = defaultdict(list)
    recipe_labels: dict[str, list[str]] = {}

    for recipe in recipes:
        recipe_id = recipe["id"]
        labels = extract_ingredients_from_recipe_text(recipe["text"])
        recipe_labels[recipe_id] = labels
        for name in labels:
            counter[name] += 1
            ingredient_to_recipes[name].append(recipe_id)

    # Deterministic order: higher frequency first, then first Chinese lexical order.
    selected_names = [name for name, count in counter.most_common() if count >= min_count]
    ingredients = [
        {
            "index": index,
            "name": name,
            "count": int(counter[name]),
            "recipe_ids": ingredient_to_recipes[name],
        }
        for index, name in enumerate(selected_names)
    ]
    selected_set = set(selected_names)
    filtered_labels = {
        recipe_id: [name for name in labels if name in selected_set]
        for recipe_id, labels in recipe_labels.items()
    }

    payload: dict[str, object] = {
        "count": len(ingredients),
        "min_count": int(min_count),
        "ingredients": ingredients,
    }

    vocab_path = Path(vocab_path)
    labels_path = Path(labels_path)
    vocab_path.parent.mkdir(parents=True, exist_ok=True)
    labels_path.parent.mkdir(parents=True, exist_ok=True)
    vocab_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    labels_path.write_text(json.dumps(filtered_labels, ensure_ascii=False, indent=2), encoding="utf-8")
    return payload


def parse_args(argv: Iterable[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build ingredient vocabulary from recipes.json")
    parser.add_argument("--recipes", type=Path, default=PROJECT_ROOT / "data" / "recipes.json")
    parser.add_argument("--vocab-out", type=Path, default=PROJECT_ROOT / "data" / "ingredient_vocab.json")
    parser.add_argument("--labels-out", type=Path, default=PROJECT_ROOT / "data" / "recipe_ingredient_labels.json")
    parser.add_argument("--min-count", type=int, default=1)
    return parser.parse_args(argv)


def main(argv: Iterable[str] | None = None) -> None:
    args = parse_args(argv)
    payload = build_ingredient_vocab(
        recipes_path=args.recipes,
        vocab_path=args.vocab_out,
        labels_path=args.labels_out,
        min_count=args.min_count,
    )
    print(f"✅ 食材词表已生成: {args.vocab_out} ({payload['count']} 个食材)")
    print(f"✅ 菜谱-食材标签表已生成: {args.labels_out}")


if __name__ == "__main__":
    main()
