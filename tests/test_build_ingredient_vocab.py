import importlib.util
import json
import sys
from pathlib import Path


MODULE_PATH = Path(__file__).resolve().parents[1] / "cloud_training" / "1_1_build_ingredient_vocab.py"


def load_module():
    spec = importlib.util.spec_from_file_location("build_ingredient_vocab", MODULE_PATH)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def test_extract_ingredients_from_recipe_text_reads_main_and_auxiliary_sections_only():
    module = load_module()
    text = """[东北凉菜老虎菜]
主料
黄瓜[200g (推荐)]
辣椒[50g (推荐)]
大葱[100g (推荐)]
辅料
香菜[30g]
大蒜[20g]
调味料
咸盐[3g]
海鲜酱油[15ml]

操作方法
1. 将黄瓜、辣椒、大葱清洗干净。
"""

    assert module.extract_ingredients_from_recipe_text(text) == ["黄瓜", "辣椒", "大葱", "香菜", "大蒜"]


def test_build_ingredient_vocab_writes_vocab_and_recipe_label_map(tmp_path):
    module = load_module()
    recipes_path = tmp_path / "recipes.json"
    vocab_path = tmp_path / "ingredient_vocab.json"
    labels_path = tmp_path / "recipe_ingredient_labels.json"
    recipes_path.write_text(
        json.dumps(
            [
                {"id": "recipe_0001", "text": "[菜A]\n主料\n黄瓜[200g]\n鸡蛋[2个]\n调味料\n盐[2g]"},
                {"id": "recipe_0002", "text": "[菜B]\n主料\n黄瓜[100g]\n番茄[1个]\n辅料\n大蒜[10g]"},
            ],
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    payload = module.build_ingredient_vocab(
        recipes_path=recipes_path,
        vocab_path=vocab_path,
        labels_path=labels_path,
        min_count=1,
    )

    vocab = json.loads(vocab_path.read_text(encoding="utf-8"))
    labels = json.loads(labels_path.read_text(encoding="utf-8"))

    assert payload == vocab
    assert vocab["count"] == 4
    assert [item["name"] for item in vocab["ingredients"]] == ["黄瓜", "鸡蛋", "番茄", "大蒜"]
    assert vocab["ingredients"][0]["recipe_ids"] == ["recipe_0001", "recipe_0002"]
    assert labels["recipe_0001"] == ["黄瓜", "鸡蛋"]
    assert labels["recipe_0002"] == ["黄瓜", "番茄", "大蒜"]
