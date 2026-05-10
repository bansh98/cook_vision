import os
import sys
import shutil
import subprocess
import importlib.util
from pathlib import Path

# ==========================================
# 1. 强制环境配置 (解决依赖冲突与乱码)
# ==========================================
os.environ['PYTHONUTF8'] = '1'  # 强制 Python 使用 UTF-8
os.environ['TF_USE_LEGACY_KERAS'] = '1'  # 强制使用兼容版 Keras 引擎
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'  # 禁用 oneDNN 保证量化稳定性

import torch
import numpy as np
from PIL import Image

# 基础路径自动配置
ROOT = Path(r"E:\aaaschool\cookbook\camera\TinyRecipe-VLM")
MODEL_DEF_PATH = ROOT / "cloud_training" / "2_2_train_ingredient_detector.py"
PTH_PATH = ROOT / "models" / "core_ingredient_detector.pth"
ONNX_PATH = ROOT / "models" / "core_ingredient_detector.onnx"
SAVED_MODEL_DIR = ROOT / "models" / "core_ingredient_detector_saved_model"
TFLITE_PATH = ROOT / "models" / "core_ingredient_detector_int8.tflite"
MODEL_HEADER_PATH = ROOT / "esp32" / "main" / "model_data.h"
IMG_DIR = ROOT / "data" / "train" / "images"


# ==========================================
# 2. 核心处理逻辑
# ==========================================

def load_model_class():
    """解决数字开头文件名无法 import 的问题"""
    spec = importlib.util.spec_from_file_location("model_def", MODEL_DEF_PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.TinyIngredientDetector


def export_onnx():
    print("\n--- Step 1: 导出固定尺寸 ONNX ---")
    DetectorClass = load_model_class()

    # 加载 PyTorch 权重
    checkpoint = torch.load(PTH_PATH, map_location="cpu")
    num_classes = checkpoint.get("num_classes") or 56

    model = DetectorClass(num_classes=num_classes)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    # 强制固定尺寸 1x3x96x96 (ESP32-S3 不支持动态 Batch)
    dummy_input = torch.randn(1, 3, 96, 96)
    torch.onnx.export(
        model, dummy_input, str(ONNX_PATH),
        input_names=['input'], output_names=['output'],
        opset_version=13,
        do_constant_folding=True
    )
    print(f"✅ ONNX 已生成: {ONNX_PATH}")


def convert_to_saved_model():
    print("\n--- Step 2: ONNX 转 SavedModel ---")
    if SAVED_MODEL_DIR.exists():
        shutil.rmtree(SAVED_MODEL_DIR)

    # -tb tf_converter: 针对新版 onnx2tf，强制走 TF 路径以生成 .pb 文件
    # -osd: 输出标准 SavedModel 结构
    # -n: 禁止自动生成全精度 tflite
    cmd = [
        sys.executable, "-m", "onnx2tf",
        "-i", str(ONNX_PATH),
        "-o", str(SAVED_MODEL_DIR),
        "-osd",
        "-tb", "tf_converter",
        "-n"
    ]

    # 调用转换器并强制使用 UTF-8 编码读取日志
    result = subprocess.run(cmd, capture_output=True, text=True, encoding='utf-8', errors='ignore')

    # 自动定位生成的 saved_model.pb (处理潜在的目录偏移)
    pb_files = list(SAVED_MODEL_DIR.rglob("saved_model.pb"))
    if not pb_files:
        print("❌ 转换器详细日志:\n", result.stdout)
        raise RuntimeError("转换失败：未检测到 saved_model.pb 文件")

    # 修正目录层级
    actual_pb_dir = pb_files[0].parent
    if actual_pb_dir != SAVED_MODEL_DIR:
        print(f"💡 修正目录偏移: {actual_pb_dir} -> {SAVED_MODEL_DIR}")
        for item in actual_pb_dir.iterdir():
            target_path = SAVED_MODEL_DIR / item.name
            if target_path.exists():
                if target_path.is_dir():
                    shutil.rmtree(target_path)
                else:
                    target_path.unlink()
            shutil.move(str(item), str(target_path))

    print(f"✅ SavedModel 准备就绪: {SAVED_MODEL_DIR}")


def convert_to_int8():
    print("\n--- Step 3: 执行 INT8 最终量化 (纯净模式) ---")
    import tensorflow as tf

    def representative_dataset():
        """提供生鲜图片用于压缩校准"""
        img_files = []
        for ext in ["*.jpg", "*.jpeg", "*.png"]:
            img_files.extend(list(IMG_DIR.glob(ext)))

        if not img_files:
            raise ValueError(f"❌ 错误：在 {IMG_DIR} 中没找到校准图片！")

        print(f"📸 正在读取 {min(len(img_files), 50)} 张图片进行校准...")

        for p in img_files[:50]:
            try:
                img = Image.open(p).convert("RGB").resize((96, 96))
                arr = np.array(img, dtype=np.float32) / 255.0
                arr = (arr - 0.5) / 0.5  # 匹配训练时的 Normalize

                # 重要：SavedModel 的输入已是 NHWC (1, 96, 96, 3)
                arr = arr[None, ...]
                yield [arr]
            except Exception as e:
                print(f"⚠️ 跳过损坏图片 {p.name}: {e}")

    # 加载转换器
    print("🚀 正在加载模型并配置量化参数...")
    converter = tf.lite.TFLiteConverter.from_saved_model(str(SAVED_MODEL_DIR))

    # 设置全量化选项
    converter.optimizations = [tf.lite.Optimize.DEFAULT]
    converter.representative_dataset = representative_dataset

    # 强制全 INT8 量化 (ESP32-S3 硬件加速需求)
    converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
    converter.inference_input_type = tf.int8
    converter.inference_output_type = tf.int8

    # 注意：此处不再设置 supported_types，避免与 TFLITE_BUILTINS_INT8 冲突

    print("⚙️ 正在执行数值校准并压缩模型...")
    tflite_model = converter.convert()

    # 保存最终产物
    TFLITE_PATH.parent.mkdir(parents=True, exist_ok=True)
    TFLITE_PATH.write_bytes(tflite_model)
    print(f"\n🎉 终极大功告成！ESP32-S3 专用模型已生成:\n{TFLITE_PATH}")


def export_model_header():
    print("\n--- Step 4: TFLite 转 ESP32 C header ---")
    data = TFLITE_PATH.read_bytes()
    MODEL_HEADER_PATH.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "#pragma once",
        "#include <cstddef>",
        "#include <cstdint>",
        "",
        "const unsigned char g_model_data[] = {",
    ]
    for start in range(0, len(data), 12):
        chunk = data[start : start + 12]
        lines.append("  " + ", ".join(f"0x{byte:02x}" for byte in chunk) + ",")
    lines.extend(
        [
            "};",
            f"const unsigned int g_model_data_len = {len(data)};",
            "",
        ]
    )
    MODEL_HEADER_PATH.write_text("\n".join(lines), encoding="utf-8")
    print(f"✅ ESP32 model header 已生成: {MODEL_HEADER_PATH} ({len(data)} bytes)")


# ==========================================
# 3. 执行入口
# ==========================================
if __name__ == "__main__":
    try:
        export_onnx()
        convert_to_saved_model()
        convert_to_int8()
        export_model_header()
    except Exception as e:
        print(f"\n❌ 任务流程中断: {e}")
