<div align="center">

# 🍳 TinyRecipe-VLM 

**基于 ESP32-S3 的极致边缘 AI 食材识别与菜谱推荐系统**

[![Platform](https://img.shields.io/badge/Platform-ESP32--S3-orange.svg)](https://www.espressif.com/)
[![Framework](https://img.shields.io/badge/Framework-ESP--IDF-blue.svg)](https://github.com/espressif/esp-idf)
[![Deep Learning](https://img.shields.io/badge/AI-PyTorch%20%7C%20TensorFlow%20Lite-FF6F00.svg)](https://pytorch.org/)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

*将算力巨兽关进单片机的笼子：用 1.8MB 的模型，在几十块钱的硬件上实现生鲜食材的精准识别。*

</div>

---

## 📖 项目简介

**TinyRecipe-VLM** 是一个完整的端到端（End-to-End）边缘计算计算机视觉项目。它旨在通过搭载摄像头的低成本微控制器（ESP32-S3），在**完全断网**的纯离线环境下，抓取物理世界的食材图像，利用深度学习模型进行推理分类，并最终输出匹配的菜谱步骤。

本项目从数据爬取、模型构建、INT8 极度量化，一路打通到 C 语言头文件转换和裸机 C++ 推理，展示了 TinyML 在智能家居（如智能冰箱、智能菜板）领域的巨大潜力。

## ✨ 核心特性

- **📸 纯离线视觉推理**：无需依赖云端 API，告别网络延迟与隐私泄露风险。
- **🧠 极致模型压缩**：使用 TensorFlow Lite 将模型量化为 INT8 格式，整体模型文件体积控制在 **~1.8MB**。
- **⚡ 硬件资源榨取**：完美适配 ESP32-S3 的 **双核 240MHz + 8MB PSRAM (OPI) + 16MB Flash** 架构，拒绝内存溢出（OOM）。
- **🍳 智能菜谱推荐**：内置轻量级映射字典，将模型输出的置信度（Probability）转化为动态缺失度（Missing Count），精准匹配推荐菜谱。
- **💾 外设全面打通**：支持原生 Camera 接口取流抓图，并支持挂载 FAT32 SD 卡进行图像落盘与测试。

---

## 🛠️ 硬件与环境依赖

### 硬件清单
* **主控板**：GOOUUU ESP32-S3-CAM (或类似搭载 **N16R8** 模组的开发板)
* **摄像头**：OV2640 (输出 VGA 尺寸 / RGB565 / JPEG)
* **存储外设**：Micro SD 卡（FAT32 格式，用于保存测试样例）

### 软件环境
* **PC 端 (模型训练)**：Python 3.8+, PyTorch, TensorFlow
* **单片机端 (固件编译)**：Ubuntu 环境，[ESP-IDF v5.0+](https://docs.espressif.com/projects/esp-idf/zh_CN/latest/esp32s3/get-started/index.html)

---

## 🚀 快速开始 (Quick Start)

整个项目的生命周期分为两大部分：**PC端炼丹（训练）** 与 **ESP32端部署（推理）**。

### Phase 1: PC端数据获取与模型训练

1. **安装 Python 依赖库**
   ```bash
   pip install torch torchvision numpy pillow tensorflow
   ```

2. **采集训练数据**
   运行自动化爬虫脚本，获取食材的训练图片集：
   ```bash
   python cloud_training/2_1_auto_download_images.py
   ```

3. **训练轻量级 CNN 模型**
   开始训练，并将模型保存为 `.pth` 格式：
   ```bash
   python cloud_training/2_2_train_ingredient_detector.py
   ```

4. **模型 INT8 量化转换**
   将浮点模型极度压缩，生成适用于单片机的 `.tflite` 文件：
   ```bash
   python cloud_training/3_1_finish_tflite.py
   ```

5. **生成 C 语言头文件**
   将 `.tflite` 转换为十六进制 C 数组 `model_data.h`：
   ```bash
   python esp32/tools/tflite_to_header.py models/tiny_ingredient_detector_int8.tflite esp32/main/model_data.h
   ```

### Phase 2: ESP32-S3 固件编译与烧录

1. **激活 ESP-IDF 环境并配置目标芯片**
   ```bash
   cd esp32/
   get_idf   # 或者 . $HOME/esp/esp-idf/export.sh
   idf.py set-target esp32s3
   ```

2. **硬件菜单配置 (Menuconfig)**
   ```bash
   idf.py menuconfig
   ```
   > ⚠️ **关键配置**：
   > - `Component config` -> `ESP32S3-Specific` -> 开启 `Support for external, SPI-connected RAM` -> 选择 `Octal Mode PSRAM`。
   > - `Serial flasher config` -> `Flash size` -> 改为 `16 MB`。

3. **编译、烧录并监控串口**
   ```bash
   idf.py -p /dev/ttyACM0 build flash monitor
   ```
   *(注：Windows 环境请将 `/dev/ttyACM0` 替换为 `COMx`)*

---

## 📊 性能表现与评估

在 `96x96` 的输入分辨率下，我们的模型能够稳定提取图像特征。
* **置信度门槛 (Threshold)**：默认设定为 `0.25` (25%)。
* **测试结果示例**：对于包含单一清晰主体的生鲜食材（如鸡蛋），测试置信度可达 `0.615` (61.5%)，成功触发完整且具体的菜谱推荐流水线。

```text
[ESP32 Serial Output]
Top model predictions:
 * egg   prob=0.615  index=21
 
Recommended recipes:
1. [苦菊沙拉] (recipe_0073)
   score=0.942, matched=egg, missing_count=0
   1. 将苦菊洗净，沥干水分后切成3-4厘米长的段状备用。
   2. 将鸡蛋打入碗中，用筷子充分搅打均匀...
```

---

## 🗺️ 未来展望 (Roadmap)

- [ ] **引入目标检测 (Object Detection)**：计划向 FOMO (Faster Objects, More Objects) 架构演进，利用网格特征进一步消除复杂背景干扰，提升小物件识别率。
- [ ] **多模态扩展**：加入屏幕 UI 驱动，将推荐的菜谱通过 LVGL 图形库显示在开发板屏幕上。
- [ ] **知识蒸馏优化**：使用大模型（Teacher）对当前的轻量模型进行软标签蒸馏，进一步榨干 1.8MB 空间的特征提取极限。

---

## 📜 开源协议

本项目采用 [MIT License](LICENSE) 协议开源。欢迎 Fork、提交 PR 以及交流探讨 TinyML 的更多可能！
