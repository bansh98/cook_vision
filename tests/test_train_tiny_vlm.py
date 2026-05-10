import importlib.util
import json
import struct
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image


MODULE_PATH = Path(__file__).resolve().parents[1] / "cloud_training" / "2_train_tiny_vlm.py"


def load_module():
    spec = importlib.util.spec_from_file_location("train_tiny_vlm", MODULE_PATH)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def write_fixture_dataset(tmp_path):
    image_dir = tmp_path / "images"
    image_dir.mkdir()
    image_path = image_dir / "recipe_0001.jpg"
    Image.new("RGB", (120, 100), color=(128, 64, 32)).save(image_path)

    recipe_map = {
        "vector_dim": 4,
        "count": 2,
        "dtype": "float32",
        "recipes": [
            {"index": 0, "id": "recipe_0001", "text": "fixture one"},
            {"index": 1, "id": "recipe_0002", "text": "fixture two"},
        ],
    }
    map_path = tmp_path / "recipe_map.json"
    map_path.write_text(json.dumps(recipe_map, ensure_ascii=False), encoding="utf-8")

    vectors = np.asarray(
        [
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
        ],
        dtype="<f4",
    )
    vectors_path = tmp_path / "recipe_vectors.bin"
    vectors_path.write_bytes(struct.pack("<8f", *vectors.reshape(-1).tolist()))

    annotations_path = tmp_path / "train_annotations.json"
    annotations_path.write_text(
        json.dumps(
            [
                {"image": str(image_path), "recipe_id": "recipe_0001"},
            ],
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    return annotations_path, vectors_path, map_path


def test_recipe_image_dataset_returns_image_tensor_and_matching_text_vector(tmp_path):
    module = load_module()
    annotations_path, vectors_path, map_path = write_fixture_dataset(tmp_path)

    dataset = module.RecipeImageDataset(
        annotations_path=annotations_path,
        vectors_path=vectors_path,
        map_path=map_path,
        image_size=96,
    )

    image_tensor, text_vector, recipe_id = dataset[0]
    assert tuple(image_tensor.shape) == (3, 96, 96)
    assert image_tensor.dtype == module.torch.float32
    assert float(image_tensor.min()) >= -1.0
    assert float(image_tensor.max()) <= 1.0
    assert tuple(text_vector.shape) == (4,)
    assert text_vector.dtype == module.torch.float32
    assert recipe_id == "recipe_0001"
    np.testing.assert_allclose(text_vector.numpy(), [1.0, 0.0, 0.0, 0.0], atol=1e-6)


def test_tiny_recipe_vlm_outputs_l2_normalized_target_dim_vectors():
    module = load_module()
    model = module.TinyRecipeVLM(embedding_dim=4, pretrained=False)
    model.eval()

    x = module.torch.randn(2, 3, 96, 96)
    with module.torch.no_grad():
        y = model(x)

    assert tuple(y.shape) == (2, 4)
    norms = module.torch.linalg.norm(y, dim=1)
    module.torch.testing.assert_close(norms, module.torch.ones(2), atol=1e-5, rtol=1e-5)


def test_train_one_epoch_uses_positive_cosine_targets(tmp_path):
    module = load_module()
    annotations_path, vectors_path, map_path = write_fixture_dataset(tmp_path)
    dataset = module.RecipeImageDataset(annotations_path, vectors_path, map_path, image_size=96)
    loader = module.DataLoader(dataset, batch_size=1, shuffle=False)
    model = module.TinyRecipeVLM(embedding_dim=4, pretrained=False)
    optimizer = module.torch.optim.SGD(model.parameters(), lr=1e-3)
    loss_fn = module.torch.nn.CosineEmbeddingLoss()

    avg_loss = module.train_one_epoch(model, loader, optimizer, loss_fn, device="cpu")

    assert isinstance(avg_loss, float)
    assert avg_loss >= 0.0
