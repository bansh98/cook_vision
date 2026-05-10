import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image


MODULE_PATH = Path(__file__).resolve().parents[1] / "cloud_training" / "2_2_train_ingredient_detector.py"


def load_module():
    spec = importlib.util.spec_from_file_location("train_ingredient_detector", MODULE_PATH)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def write_fixture_dataset(tmp_path):
    image_dir = tmp_path / "images"
    image_dir.mkdir()
    cucumber = image_dir / "cucumber.jpg"
    egg = image_dir / "egg.jpg"
    Image.new("RGB", (120, 100), color=(0, 255, 0)).save(cucumber)
    Image.new("RGB", (100, 120), color=(255, 255, 255)).save(egg)

    vocab_path = tmp_path / "ingredient_vocab.json"
    vocab_path.write_text(
        json.dumps(
            {
                "count": 3,
                "ingredients": [
                    {"index": 0, "name": "黄瓜", "count": 2, "recipe_ids": ["recipe_0001"]},
                    {"index": 1, "name": "鸡蛋", "count": 1, "recipe_ids": ["recipe_0001"]},
                    {"index": 2, "name": "番茄", "count": 1, "recipe_ids": ["recipe_0002"]},
                ],
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    annotations_path = tmp_path / "ingredient_train_annotations.json"
    annotations_path.write_text(
        json.dumps(
            [
                {"image": str(cucumber), "ingredient": "黄瓜", "ingredient_index": 0},
                {"image": str(egg), "ingredient": "鸡蛋", "ingredient_index": 1},
            ],
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    return annotations_path, vocab_path


def test_ingredient_image_dataset_returns_image_tensor_and_multi_hot_label(tmp_path):
    module = load_module()
    annotations_path, vocab_path = write_fixture_dataset(tmp_path)

    dataset = module.IngredientImageDataset(annotations_path, vocab_path, image_size=96)
    image_tensor, label_vector, ingredient_name = dataset[0]

    assert tuple(image_tensor.shape) == (3, 96, 96)
    assert image_tensor.dtype == module.torch.float32
    assert float(image_tensor.min()) >= -1.0
    assert float(image_tensor.max()) <= 1.0
    assert tuple(label_vector.shape) == (3,)
    assert label_vector.dtype == module.torch.float32
    np.testing.assert_allclose(label_vector.numpy(), [1.0, 0.0, 0.0], atol=1e-6)
    assert ingredient_name == "黄瓜"


def test_ingredient_classifier_outputs_logits_for_each_ingredient():
    module = load_module()
    model = module.TinyIngredientDetector(num_classes=3, pretrained=False)
    model.eval()

    x = module.torch.randn(2, 3, 96, 96)
    with module.torch.no_grad():
        logits = model(x)

    assert tuple(logits.shape) == (2, 3)


def test_recipe_ranking_from_detected_ingredients_scores_overlap(tmp_path):
    module = load_module()
    _annotations_path, vocab_path = write_fixture_dataset(tmp_path)
    recipe_labels_path = tmp_path / "recipe_ingredient_labels.json"
    recipe_labels_path.write_text(
        json.dumps(
            {
                "recipe_0001": ["黄瓜", "鸡蛋"],
                "recipe_0002": ["番茄"],
                "recipe_0003": ["黄瓜", "番茄"],
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    rankings = module.rank_recipes_by_detected_ingredients(
        detected_ingredients=["黄瓜", "鸡蛋"],
        recipe_labels_path=recipe_labels_path,
        top_k=2,
    )

    assert rankings == [
        {"recipe_id": "recipe_0001", "score": 1.0, "matched_ingredients": ["黄瓜", "鸡蛋"]},
        {"recipe_id": "recipe_0003", "score": 0.5, "matched_ingredients": ["黄瓜"]},
    ]


def test_train_one_epoch_uses_bce_multilabel_loss(tmp_path):
    module = load_module()
    annotations_path, vocab_path = write_fixture_dataset(tmp_path)
    dataset = module.IngredientImageDataset(annotations_path, vocab_path, image_size=96)
    loader = module.DataLoader(dataset, batch_size=2, shuffle=False)
    model = module.TinyIngredientDetector(num_classes=3, pretrained=False)
    optimizer = module.torch.optim.SGD(model.parameters(), lr=1e-3)
    loss_fn = module.torch.nn.BCEWithLogitsLoss()

    avg_loss = module.train_one_epoch(model, loader, optimizer, loss_fn, device="cpu")

    assert isinstance(avg_loss, float)
    assert avg_loss >= 0.0
