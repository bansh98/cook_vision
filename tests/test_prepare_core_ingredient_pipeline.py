import importlib.util
import json
import sys
from pathlib import Path

from PIL import Image


MODULE_PATH = Path(__file__).resolve().parents[1] / "cloud_training" / "4_prepare_core_ingredient_pipeline.py"


def load_module():
    spec = importlib.util.spec_from_file_location("prepare_core_ingredient_pipeline", MODULE_PATH)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def test_prepare_core_pipeline_from_classification_dataset(tmp_path):
    module = load_module()
    dataset = tmp_path / "roboflow"
    egg_dir = dataset / "train" / "egg"
    tomato_dir = dataset / "valid" / "tomato"
    egg_dir.mkdir(parents=True)
    tomato_dir.mkdir(parents=True)
    Image.new("RGB", (32, 32), color=(255, 255, 255)).save(egg_dir / "egg.jpg")
    Image.new("RGB", (32, 32), color=(255, 0, 0)).save(tomato_dir / "tomato.jpg")

    class_map = tmp_path / "class_map.json"
    class_map.write_text(
        json.dumps({"egg": ["鸡蛋"], "tomato": ["番茄", "西红柿"]}, ensure_ascii=False),
        encoding="utf-8",
    )
    labels = tmp_path / "recipe_ingredient_labels.json"
    labels.write_text(
        json.dumps({"recipe_0001": ["鸡蛋", "番茄"], "recipe_0002": ["土豆"]}, ensure_ascii=False),
        encoding="utf-8",
    )
    recipes = tmp_path / "recipes.json"
    recipes.write_text(
        json.dumps([{"id": "recipe_0001", "name": "番茄炒蛋"}], ensure_ascii=False),
        encoding="utf-8",
    )

    vocab_out = tmp_path / "core_vocab.json"
    annotations_out = tmp_path / "core_annotations.json"
    table_out = tmp_path / "core_recipe_table.json"
    header_out = tmp_path / "core_recipe_table.h"

    module.main(
        [
            "--roboflow-dir",
            str(dataset),
            "--class-map",
            str(class_map),
            "--legacy-labels",
            str(labels),
            "--recipes",
            str(recipes),
            "--vocab-out",
            str(vocab_out),
            "--annotations-out",
            str(annotations_out),
            "--recipe-table-out",
            str(table_out),
            "--c-header-out",
            str(header_out),
        ]
    )

    vocab = json.loads(vocab_out.read_text(encoding="utf-8"))
    annotations = json.loads(annotations_out.read_text(encoding="utf-8"))
    table = json.loads(table_out.read_text(encoding="utf-8"))

    assert [item["name"] for item in vocab["ingredients"]] == ["egg", "tomato"]
    assert len(annotations) == 2
    assert table["recipe_count"] == 1
    assert table["recipes"][0]["name"] == "番茄炒蛋"
    assert table["recipes"][0]["core_class_names"] == ["egg", "tomato"]
    assert int(table["recipes"][0]["core_mask"]) == 3
    assert "CORE_RECIPES" in header_out.read_text(encoding="utf-8")
