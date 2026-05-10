import importlib.util
import sys
from pathlib import Path

import numpy as np
from PIL import Image


MODULE_PATH = Path(__file__).resolve().parents[1] / "cloud_training" / "3_quantize_export.py"


def load_module():
    spec = importlib.util.spec_from_file_location("quantize_export", MODULE_PATH)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def test_collect_representative_images_accepts_directory_and_file(tmp_path):
    module = load_module()
    image_dir = tmp_path / "images"
    image_dir.mkdir()
    img1 = image_dir / "a.jpg"
    img2 = tmp_path / "b.png"
    Image.new("RGB", (20, 10), color=(255, 0, 0)).save(img1)
    Image.new("RGB", (12, 16), color=(0, 255, 0)).save(img2)

    images = module.collect_representative_images([image_dir, img2], max_images=10)

    assert img1 in images
    assert img2 in images


def test_preprocess_representative_image_nchw_float32_range(tmp_path):
    module = load_module()
    img = tmp_path / "sample.jpg"
    Image.new("RGB", (120, 80), color=(128, 64, 32)).save(img)

    arr = module.preprocess_representative_image(img, image_size=96, input_layout="nchw")

    assert arr.shape == (1, 3, 96, 96)
    assert arr.dtype == np.float32
    assert arr.min() >= -1.0
    assert arr.max() <= 1.0


def test_representative_dataset_yields_list_with_expected_shape(tmp_path):
    module = load_module()
    img = tmp_path / "sample.jpg"
    Image.new("RGB", (32, 32), color=(10, 20, 30)).save(img)

    generator = module.representative_dataset_gen([img], image_size=96, input_layout="nchw")
    batch = next(generator)

    assert isinstance(batch, list)
    assert batch[0].shape == (1, 3, 96, 96)
    assert batch[0].dtype == np.float32


def test_parse_shape_supports_nchw_and_nhwc():
    module = load_module()

    assert module.input_shape_for_layout(96, "nchw") == (1, 3, 96, 96)
    assert module.input_shape_for_layout(96, "nhwc") == (1, 96, 96, 3)
