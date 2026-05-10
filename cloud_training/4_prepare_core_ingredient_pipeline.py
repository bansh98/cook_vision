#!/usr/bin/env python3
"""Prepare the core-ingredient pipeline for embedded recipe recommendation.

This script converts a small Roboflow-style ingredient dataset into the same
annotation/vocabulary format used by 2_2_train_ingredient_detector.py, then
builds an ESP32-friendly recipe table where each recipe is represented by a
64-bit mask over the trainable core ingredient classes.

Supported dataset layouts:
1. Classification export:
   dataset/train/egg/*.jpg
   dataset/valid/tomato/*.jpg

2. YOLO export:
   dataset/data.yaml
   dataset/train/images/*.jpg
   dataset/train/labels/*.txt
"""

from __future__ import annotations

import argparse
import ast
import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterable


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CLASS_MAP = PROJECT_ROOT / "data" / "core_ingredient_class_map.json"
DEFAULT_LEGACY_LABELS = PROJECT_ROOT / "data" / "recipe_ingredient_labels.json"
DEFAULT_RECIPES = PROJECT_ROOT / "data" / "recipes.json"
DEFAULT_VOCAB_OUT = PROJECT_ROOT / "data" / "core_ingredient_vocab.json"
DEFAULT_ANNOTATIONS_OUT = PROJECT_ROOT / "data" / "core_ingredient_train_annotations.json"
DEFAULT_RECIPE_TABLE_OUT = PROJECT_ROOT / "data" / "core_recipe_table.json"
DEFAULT_C_HEADER_OUT = PROJECT_ROOT / "models" / "core_recipe_table.h"

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
SPLIT_DIRS = ("train", "valid", "val", "test")


def load_json(path: str | Path) -> Any:
    with Path(path).open("r", encoding="utf-8") as f:
        return json.load(f)


def write_json(path: str | Path, payload: Any) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def normalize_class_name(value: str) -> str:
    name = str(value or "").strip().lower()
    name = name.replace("_", " ").replace("-", " ")
    name = re.sub(r"\s+", " ", name)
    return name


def normalize_recipe_ingredient(value: str) -> str:
    name = str(value or "").strip()
    name = re.sub(r"\[[^\]]*$", "", name)
    name = re.sub(r"[0-9]+(?:\.[0-9]+)?\s*(?:g|kg|ml|个|只|根|块|片|颗|条|朵|把|杯|勺|克|毫升).*", "", name)
    name = re.sub(r"\s+", "", name)
    return name.strip("[]（）()，,、。:：;；")


def load_class_map(path: str | Path) -> dict[str, list[str]]:
    raw = load_json(path)
    if not isinstance(raw, dict):
        raise ValueError("class map must be a JSON object")
    result: dict[str, list[str]] = {}
    for key, values in raw.items():
        if isinstance(values, str):
            values = [values]
        if not isinstance(values, list):
            raise ValueError(f"class map value for {key!r} must be a string or list")
        cleaned = [normalize_recipe_ingredient(str(v)) for v in values if normalize_recipe_ingredient(str(v))]
        result[normalize_class_name(str(key))] = sorted(set(cleaned), key=cleaned.index)
    return result


def canonical_class_name(name: str) -> str:
    normalized = normalize_class_name(name)
    aliases = {
        "": "",
        "unknown 0": "",
        "egg ": "egg",
        "egg": "egg",
        "egg_": "egg",
        "lemon": "lemon",
        "peper": "pepper",
        "chilli": "chili",
        "coconuts": "coconut",
        "grapes": "grape",
        "oysters": "oyster",
        "peas": "pea",
        "lobster tails": "lobster",
    }
    return aliases.get(normalized, normalized)


def parse_simple_yaml_classes(yaml_path: str | Path) -> list[str]:
    text = Path(yaml_path).read_text(encoding="utf-8")
    names_match = re.search(r"(?ms)^names:\s*(.*?)^(?:[A-Za-z_][\w-]*:|\Z)", text)
    if not names_match:
        return []
    block = names_match.group(1).strip()
    inline = re.match(r"^\[(.*)\]$", block, flags=re.S)
    if inline:
        try:
            values = ast.literal_eval(block)
            if isinstance(values, list):
                return [str(value) for value in values]
        except (SyntaxError, ValueError):
            pass
        return [part.strip().strip("'\"") for part in inline.group(1).split(",") if part.strip()]

    indexed: dict[int, str] = {}
    ordered: list[str] = []
    for raw_line in block.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        item = re.match(r"^-\s*(.+)$", line)
        keyed = re.match(r"^(\d+):\s*(.+)$", line)
        if item:
            ordered.append(item.group(1).strip().strip("'\""))
        elif keyed:
            indexed[int(keyed.group(1))] = keyed.group(2).strip().strip("'\"")
    if indexed:
        return [indexed[i] for i in sorted(indexed)]
    return ordered


def find_label_file(image_path: Path, split_dir: Path) -> Path | None:
    relative = image_path.relative_to(split_dir / "images")
    label_path = split_dir / "labels" / relative.with_suffix(".txt")
    return label_path if label_path.exists() else None


def collect_yolo_annotations(dataset_dir: Path, class_names: list[str]) -> list[dict[str, object]]:
    annotations: list[dict[str, object]] = []
    for split_name in SPLIT_DIRS:
        split_dir = dataset_dir / split_name
        image_dir = split_dir / "images"
        if not image_dir.exists():
            continue
        for image_path in sorted(p for p in image_dir.rglob("*") if p.suffix.lower() in IMAGE_EXTS):
            label_path = find_label_file(image_path, split_dir)
            if label_path is None:
                continue
            indices: list[int] = []
            for line in label_path.read_text(encoding="utf-8").splitlines():
                parts = line.strip().split()
                if not parts:
                    continue
                class_index = int(float(parts[0]))
                if 0 <= class_index < len(class_names) and class_index not in indices:
                    indices.append(class_index)
            if not indices:
                continue
            names = [class_names[i] for i in indices]
            annotations.append(
                {
                    "image": str(image_path.resolve()),
                    "ingredients": names,
                    "source": "roboflow_yolo",
                    "split": split_name,
                }
            )
    return annotations


def collect_classification_annotations(dataset_dir: Path) -> tuple[list[dict[str, object]], list[str]]:
    class_counter: Counter[str] = Counter()
    rows: list[tuple[Path, str, str]] = []
    roots = [dataset_dir / split for split in SPLIT_DIRS if (dataset_dir / split).exists()]
    if not roots:
        roots = [dataset_dir]

    for root in roots:
        split = root.name if root.name in SPLIT_DIRS else "train"
        for class_dir in sorted(p for p in root.iterdir() if p.is_dir()):
            if class_dir.name.lower() in {"images", "labels"}:
                continue
            class_name = normalize_class_name(class_dir.name)
            for image_path in sorted(p for p in class_dir.rglob("*") if p.suffix.lower() in IMAGE_EXTS):
                class_counter[class_name] += 1
                rows.append((image_path, class_name, split))

    class_names = [name for name, _count in class_counter.most_common()]
    class_names.sort()
    annotations = [
        {
            "image": str(image_path.resolve()),
            "ingredient": class_name,
            "ingredient_index": class_names.index(class_name),
            "source": "roboflow_classification",
            "split": split,
        }
        for image_path, class_name, split in rows
    ]
    return annotations, class_names


def load_or_infer_roboflow_dataset(dataset_dir: str | Path) -> tuple[list[dict[str, object]], list[str]]:
    dataset_dir = Path(dataset_dir)
    yaml_path = dataset_dir / "data.yaml"
    if yaml_path.exists():
        class_names = [
            normalize_class_name(name) or f"unknown_{index}"
            for index, name in enumerate(parse_simple_yaml_classes(yaml_path))
        ]
        if not class_names:
            raise ValueError(f"Could not read class names from {yaml_path}")
        annotations = collect_yolo_annotations(dataset_dir, class_names)
        return annotations, class_names
    return collect_classification_annotations(dataset_dir)


def canonicalize_dataset_labels(
    annotations: list[dict[str, object]],
    class_names: list[str],
) -> tuple[list[dict[str, object]], list[str]]:
    canonical_by_original_index = {
        index: canonical_class_name(name)
        for index, name in enumerate(class_names)
    }
    canonical_names: list[str] = []
    converted: list[dict[str, object]] = []

    for item in annotations:
        row = dict(item)
        names: list[str] = []
        if "ingredient_indices" in row:
            source_indices = [int(index) for index in row["ingredient_indices"]]
            names = [canonical_by_original_index.get(index, "") for index in source_indices]
        elif "ingredients" in row:
            names = [canonical_class_name(str(name)) for name in row["ingredients"]]
        elif "ingredient_index" in row:
            index = int(row["ingredient_index"])
            names = [canonical_by_original_index.get(index, "")]
        elif "ingredient" in row:
            names = [canonical_class_name(str(row["ingredient"]))]

        names = [name for name in dict.fromkeys(names) if name]
        if not names:
            continue
        for name in names:
            if name not in canonical_names:
                canonical_names.append(name)
        if len(names) == 1:
            row.pop("ingredients", None)
            row.pop("ingredient_indices", None)
            row["ingredient"] = names[0]
        else:
            row.pop("ingredient", None)
            row.pop("ingredient_index", None)
            row["ingredients"] = names
        converted.append(row)

    canonical_names.sort()
    index_by_name = {name: index for index, name in enumerate(canonical_names)}
    for row in converted:
        if "ingredients" in row:
            row["ingredient_indices"] = [index_by_name[str(name)] for name in row["ingredients"]]
        else:
            row["ingredient_index"] = index_by_name[str(row["ingredient"])]
    return converted, canonical_names


def filter_and_index_annotations(
    annotations: list[dict[str, object]],
    class_names: list[str],
    max_classes: int,
) -> tuple[list[dict[str, object]], list[str], dict[str, int]]:
    counts: Counter[str] = Counter()
    for item in annotations:
        names = item.get("ingredients") if "ingredients" in item else [item.get("ingredient")]
        for name in names if isinstance(names, list) else []:
            counts[normalize_class_name(str(name))] += 1

    ordered = [normalize_class_name(name) for name in class_names if counts[normalize_class_name(name)] > 0]
    if max_classes > 0:
        ordered = ordered[:max_classes]
    index_by_name = {name: i for i, name in enumerate(ordered)}

    converted: list[dict[str, object]] = []
    for item in annotations:
        if "ingredients" in item:
            names = [normalize_class_name(str(name)) for name in item["ingredients"]]
            kept = [name for name in names if name in index_by_name]
            if not kept:
                continue
            row = dict(item)
            row["ingredients"] = kept
            row["ingredient_indices"] = [index_by_name[name] for name in kept]
            converted.append(row)
        else:
            name = normalize_class_name(str(item.get("ingredient", "")))
            if name not in index_by_name:
                continue
            row = dict(item)
            row["ingredient"] = name
            row["ingredient_index"] = index_by_name[name]
            converted.append(row)
    return converted, ordered, index_by_name


def build_vocab(class_names: list[str], annotations: list[dict[str, object]]) -> dict[str, object]:
    counts: Counter[str] = Counter()
    for item in annotations:
        if "ingredients" in item:
            for name in item["ingredients"]:
                counts[str(name)] += 1
        else:
            counts[str(item["ingredient"])] += 1
    return {
        "count": len(class_names),
        "source": "core_roboflow_classes",
        "ingredients": [
            {
                "index": index,
                "name": name,
                "count": int(counts[name]),
                "recipe_ids": [],
            }
            for index, name in enumerate(class_names)
        ],
    }


def invert_class_map(class_map: dict[str, list[str]], class_names: list[str]) -> dict[str, list[int]]:
    alias_to_indices: dict[str, list[int]] = defaultdict(list)
    for index, class_name in enumerate(class_names):
        aliases = class_map.get(class_name, [])
        aliases.append(class_name)
        for alias in aliases:
            normalized = normalize_recipe_ingredient(alias)
            if normalized and index not in alias_to_indices[normalized]:
                alias_to_indices[normalized].append(index)
    return dict(alias_to_indices)


def recipe_name_lookup(recipes_path: str | Path) -> dict[str, str]:
    recipes = load_json(recipes_path)
    if not isinstance(recipes, list):
        return {}
    return {
        str(item.get("id")): str(item.get("name") or item.get("id"))
        for item in recipes
        if isinstance(item, dict) and item.get("id")
    }


def build_core_recipe_table(
    legacy_labels_path: str | Path,
    recipes_path: str | Path,
    class_names: list[str],
    class_map: dict[str, list[str]],
) -> dict[str, object]:
    recipe_labels = load_json(legacy_labels_path)
    if not isinstance(recipe_labels, dict):
        raise ValueError("recipe labels must be an object mapping recipe_id to labels")
    names_by_id = recipe_name_lookup(recipes_path)
    alias_to_indices = invert_class_map(class_map, class_names)

    rows: list[dict[str, object]] = []
    for recipe_id, labels in recipe_labels.items():
        if not isinstance(labels, list):
            continue
        matched_indices: list[int] = []
        matched_names: list[str] = []
        for raw in labels:
            label = normalize_recipe_ingredient(str(raw))
            for index in alias_to_indices.get(label, []):
                if index not in matched_indices:
                    matched_indices.append(index)
                    matched_names.append(class_names[index])
        if not matched_indices:
            continue
        mask = 0
        for index in matched_indices:
            if index >= 64:
                raise ValueError("ESP32 bitmask export supports at most 64 core classes")
            mask |= 1 << index
        rows.append(
            {
                "recipe_id": str(recipe_id),
                "name": names_by_id.get(str(recipe_id), str(recipe_id)),
                "core_class_indices": matched_indices,
                "core_class_names": matched_names,
                "core_mask": mask,
            }
        )
    rows.sort(key=lambda item: (len(item["core_class_indices"]), item["recipe_id"]))
    return {
        "class_count": len(class_names),
        "classes": class_names,
        "recipe_count": len(rows),
        "recipes": rows,
    }


def c_string(value: str) -> str:
    return json.dumps(str(value), ensure_ascii=False)


def write_recipe_table_header(path: str | Path, table: dict[str, object]) -> None:
    classes = [str(name) for name in table["classes"]]
    recipes = table["recipes"]
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "#pragma once",
        "#include <stdint.h>",
        "",
        f"#define CORE_INGREDIENT_COUNT {len(classes)}",
        f"#define CORE_RECIPE_COUNT {len(recipes)}",
        "",
        "typedef struct {",
        "  const char* id;",
        "  const char* name;",
        "  uint64_t ingredient_mask;",
        "} CoreRecipe;",
        "",
        "static const char* CORE_INGREDIENT_NAMES[] = {",
    ]
    lines.extend(f"  {c_string(name)}," for name in classes)
    lines.extend(["};", "", "static const CoreRecipe CORE_RECIPES[] = {"])
    for item in recipes:
        lines.append(
            f"  {{{c_string(item['recipe_id'])}, {c_string(item['name'])}, UINT64_C({int(item['core_mask'])})}},"
        )
    lines.extend(["};", ""])
    path.write_text("\n".join(lines), encoding="utf-8")


def parse_args(argv: Iterable[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Prepare Roboflow core ingredient data and recipe bitmasks.")
    parser.add_argument(
        "--roboflow-dir",
        type=Path,
        default=PROJECT_ROOT / "data",
        help="Roboflow dataset export directory. Defaults to the project data directory.",
    )
    parser.add_argument("--class-map", type=Path, default=DEFAULT_CLASS_MAP)
    parser.add_argument("--legacy-labels", type=Path, default=DEFAULT_LEGACY_LABELS)
    parser.add_argument("--recipes", type=Path, default=DEFAULT_RECIPES)
    parser.add_argument("--vocab-out", type=Path, default=DEFAULT_VOCAB_OUT)
    parser.add_argument("--annotations-out", type=Path, default=DEFAULT_ANNOTATIONS_OUT)
    parser.add_argument("--recipe-table-out", type=Path, default=DEFAULT_RECIPE_TABLE_OUT)
    parser.add_argument("--c-header-out", type=Path, default=DEFAULT_C_HEADER_OUT)
    parser.add_argument("--max-classes", type=int, default=64)
    return parser.parse_args(argv)


def main(argv: Iterable[str] | None = None) -> None:
    args = parse_args(argv)
    annotations, class_names = load_or_infer_roboflow_dataset(args.roboflow_dir)
    annotations, class_names = canonicalize_dataset_labels(annotations, class_names)
    annotations, class_names, _index_by_name = filter_and_index_annotations(
        annotations=annotations,
        class_names=class_names,
        max_classes=args.max_classes,
    )
    if not annotations:
        raise SystemExit(f"No usable images found in {args.roboflow_dir}")
    if len(class_names) > 64:
        raise SystemExit("This embedded recipe table supports at most 64 classes.")

    vocab = build_vocab(class_names, annotations)
    class_map = load_class_map(args.class_map)
    table = build_core_recipe_table(args.legacy_labels, args.recipes, class_names, class_map)

    write_json(args.vocab_out, vocab)
    write_json(args.annotations_out, annotations)
    write_json(args.recipe_table_out, table)
    write_recipe_table_header(args.c_header_out, table)

    print(f"Core classes: {len(class_names)}")
    print(f"Training images: {len(annotations)}")
    print(f"Recipes with core ingredients: {table['recipe_count']}")
    print(f"Wrote vocab: {args.vocab_out}")
    print(f"Wrote annotations: {args.annotations_out}")
    print(f"Wrote recipe table: {args.recipe_table_out}")
    print(f"Wrote C header: {args.c_header_out}")


if __name__ == "__main__":
    main()
