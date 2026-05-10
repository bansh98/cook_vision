import importlib.util
import json
import struct
import sys
from pathlib import Path

import numpy as np
import pytest


MODULE_PATH = Path(__file__).resolve().parents[1] / "cloud_training" / "1_generate_embeddings.py"


def load_module():
    spec = importlib.util.spec_from_file_location("generate_embeddings", MODULE_PATH)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


class FakeEncoder:
    def encode_texts(self, texts, batch_size=32):
        # 4-D fake embeddings; deterministic and intentionally non-normalized.
        return np.asarray(
            [[float(i + 1), float(len(text)), 0.5, -0.25] for i, text in enumerate(texts)],
            dtype=np.float32,
        )


def test_generate_embeddings_writes_binary_vectors_and_json_map(tmp_path):
    module = load_module()
    recipes_path = tmp_path / "recipes.json"
    vectors_path = tmp_path / "recipe_vectors.bin"
    map_path = tmp_path / "recipe_map.json"
    recipes_path.write_text(
        json.dumps(
            [
                {"id": "r001", "text": "番茄炒蛋，酸甜开胃"},
                {"id": "r002", "text": "土豆炖牛肉，咸香软糯"},
            ],
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    module.generate_recipe_embeddings(
        recipes_path=recipes_path,
        vectors_path=vectors_path,
        map_path=map_path,
        encoder=FakeEncoder(),
        target_dim=3,
        batch_size=2,
    )

    mapping = json.loads(map_path.read_text(encoding="utf-8"))
    assert mapping["vector_dim"] == 3
    assert mapping["count"] == 2
    assert mapping["dtype"] == "float32"
    assert mapping["recipes"] == [
        {"index": 0, "id": "r001", "text": "番茄炒蛋，酸甜开胃"},
        {"index": 1, "id": "r002", "text": "土豆炖牛肉，咸香软糯"},
    ]

    raw = vectors_path.read_bytes()
    assert len(raw) == 2 * 3 * 4
    values = struct.unpack("<6f", raw)
    vectors = np.asarray(values, dtype=np.float32).reshape(2, 3)
    assert vectors.dtype == np.float32
    np.testing.assert_allclose(np.linalg.norm(vectors, axis=1), np.ones(2), atol=1e-5)


def test_load_recipes_rejects_missing_required_fields(tmp_path):
    module = load_module()
    bad_path = tmp_path / "recipes.json"
    bad_path.write_text(json.dumps([{"id": "r001"}], ensure_ascii=False), encoding="utf-8")

    with pytest.raises(ValueError, match="id.*text"):
        module.load_recipes(bad_path)
