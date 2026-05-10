import importlib.util
import json
import sys
from pathlib import Path

from PIL import Image


MODULE_PATH = Path(__file__).resolve().parents[1] / "cloud_training" / "2_1_auto_download_images.py"


def load_module():
    spec = importlib.util.spec_from_file_location("auto_download_images", MODULE_PATH)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


class FakeImageSearchClient:
    def __init__(self):
        self.calls = []

    def search(self, keyword, limit):
        self.calls.append((keyword, limit))
        assert "生鲜" in keyword
        assert "原材料" in keyword
        assert "-成品" in keyword
        assert limit >= 2
        return [f"https://example.test/{len(self.calls)}_1.jpg", f"https://example.test/{len(self.calls)}_2.jpg"]


class FakeDownloader:
    def __init__(self):
        self.urls = []

    def download(self, url, output_path):
        self.urls.append(url)
        Image.new("RGB", (64, 64), color=(255, 0, 0)).save(output_path)
        return True


def test_extract_recipe_name_reads_first_bracketed_title():
    module = load_module()
    assert module.extract_recipe_name("[番茄炒蛋]\n主料\n番茄[200g]") == "番茄炒蛋"


def test_build_search_keyword_targets_raw_single_ingredient_not_finished_recipe():
    module = load_module()

    keyword = module.build_search_keyword("黄瓜")

    assert keyword.startswith("黄瓜 ")
    assert "生鲜" in keyword
    assert "食材" in keyword
    assert "原材料" in keyword
    assert "-成品" in keyword
    assert "-熟" in keyword


def test_download_ingredient_images_writes_single_ingredient_annotations(tmp_path):
    module = load_module()
    ingredient_vocab_path = tmp_path / "ingredient_vocab.json"
    images_dir = tmp_path / "ingredient_images"
    annotations_path = tmp_path / "ingredient_train_annotations.json"
    ingredient_vocab_path.write_text(
        json.dumps(
            {
                "count": 2,
                "ingredients": [
                    {"index": 0, "name": "黄瓜", "count": 3, "recipe_ids": ["recipe_0001", "recipe_0002"]},
                    {"index": 1, "name": "鸡蛋", "count": 1, "recipe_ids": ["recipe_0001"]},
                ],
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    search_client = FakeImageSearchClient()
    downloader = FakeDownloader()
    annotations = module.download_ingredient_images(
        ingredient_vocab_path=ingredient_vocab_path,
        images_dir=images_dir,
        annotations_path=annotations_path,
        images_per_ingredient=2,
        search_client=search_client,
        downloader=downloader,
        request_delay=0.0,
    )

    assert [call[0].split()[0] for call in search_client.calls] == ["黄瓜", "鸡蛋"]
    assert len(annotations) == 4
    assert annotations == json.loads(annotations_path.read_text(encoding="utf-8"))
    assert annotations[0]["ingredient"] == "黄瓜"
    assert annotations[0]["ingredient_index"] == 0
    assert annotations[0]["image"].endswith("ingredient_0000_黄瓜_00.jpg")
    assert Path(annotations[0]["image"]).is_file()
    assert Image.open(annotations[0]["image"]).size == (64, 64)
