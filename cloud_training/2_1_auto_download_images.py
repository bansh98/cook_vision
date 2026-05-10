#!/usr/bin/env python3
"""Download raw food ingredient images for TinyRecipe-VLM training using Bing Engine.
Optimized with Multi-threading for significantly faster downloads.
"""

from __future__ import annotations

import argparse
import json
import re
import time
import concurrent.futures
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Protocol
from urllib.parse import quote_plus
from urllib.request import Request, urlopen

from PIL import Image, ImageOps

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_IMAGES_PER_RECIPE = 3
DEFAULT_SEARCH_TIMEOUT = 8.0
DEFAULT_IMAGE_TIMEOUT = 3.0  # 核心加速点1：死链只等3秒，不行立刻切下一个
DEFAULT_USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
    "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0 Safari/537.36"
)
SAFE_FILENAME_RE = re.compile(r"[^0-9A-Za-z\u4e00-\u9fff._-]+")


class ImageSearchClient(Protocol):
    def search(self, keyword: str, limit: int) -> list[str]:
        """Return image URLs for keyword."""


class ImageDownloader(Protocol):
    def download(self, url: str, output_path: str | Path) -> bool:
        """Download and validate one image."""


@dataclass
class BingImageSearchClient:
    """Fast and reliable Bing Image Search client."""

    timeout: float = DEFAULT_SEARCH_TIMEOUT
    user_agent: str = DEFAULT_USER_AGENT

    def search(self, keyword: str, limit: int) -> list[str]:
        if limit <= 0:
            return []

        count = max(30, limit * 2)
        url = f"https://www.bing.com/images/async?q={quote_plus(keyword)}&first=0&count={count}"
        request = Request(url, headers={"User-Agent": self.user_agent})

        try:
            with urlopen(request, timeout=self.timeout) as response:  # noqa: S310
                html = response.read().decode("utf-8", errors="ignore")
            urls = re.findall(r'murl&quot;:&quot;(.*?)&quot;', html)
            seen = set()
            unique_urls = []
            for u in urls:
                if u not in seen:
                    seen.add(u)
                    unique_urls.append(u)
                    if len(unique_urls) >= limit * 2:  # 多拿几倍备用，防止死链太多
                        break
            return unique_urls
        except Exception as e:
            print(f"    [!] 搜索引擎请求异常: {e}")
            return []


@dataclass
class ValidatingImageDownloader:
    """HTTP image downloader that stores normalized RGB JPEG files."""

    timeout: float = DEFAULT_IMAGE_TIMEOUT
    min_size: int = 32
    user_agent: str = DEFAULT_USER_AGENT

    def download(self, url: str, output_path: str | Path) -> bool:
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = output_path.with_suffix(output_path.suffix + ".tmp")
        try:
            request = Request(url, headers={"User-Agent": self.user_agent})
            with urlopen(request, timeout=self.timeout) as response:  # noqa: S310
                content = response.read()
            tmp_path.write_bytes(content)

            with Image.open(tmp_path) as image:
                image = ImageOps.exif_transpose(image).convert("RGB")
                width, height = image.size
                if width < self.min_size or height < self.min_size:
                    return False
                image.save(output_path, format="JPEG", quality=92, optimize=True)
            return True
        except Exception:
            return False
        finally:
            if tmp_path.exists():
                tmp_path.unlink(missing_ok=True)


def extract_recipe_name(text: str, fallback: str = "unknown_recipe") -> str:
    text = str(text or "").strip()
    match = re.search(r"[\[【]\s*([^\]】\n\r]{1,80}?)\s*[\]】]", text)
    if match:
        name = match.group(1).strip()
        if name:
            return name

    first_line = text.splitlines()[0].strip() if text.splitlines() else ""
    return first_line[:80].strip() or fallback


def sanitize_filename_part(value: str, max_len: int = 40) -> str:
    value = SAFE_FILENAME_RE.sub("_", str(value).strip())
    value = value.strip("._-")
    return value[:max_len] or "ingredient"


def load_recipe_map(recipe_map_path: str | Path) -> list[dict[str, object]]:
    path = Path(recipe_map_path)
    with path.open("r", encoding="utf-8") as f:
        payload = json.load(f)
    recipes = payload.get("recipes")
    if not isinstance(recipes, list):
        raise ValueError("recipe_map.json must contain a recipes list")
    return recipes


def load_ingredient_vocab(ingredient_vocab_path: str | Path) -> list[dict[str, object]]:
    path = Path(ingredient_vocab_path)
    with path.open("r", encoding="utf-8") as f:
        payload = json.load(f)
    ingredients = payload.get("ingredients")
    if not isinstance(ingredients, list):
        raise ValueError("ingredient_vocab.json must contain an ingredients list")
    return ingredients


def build_search_keyword(recipe_name: str) -> str:
    return f"{recipe_name} 生鲜 食材 原材料 菜板 -成品 -熟"


# 核心加速点 2：将单张图片下载封装为独立任务，方便后续丢进多线程池
def download_single_image_task(downloader: ImageDownloader, url: str, output_path: Path,
                               meta_data: dict) -> dict | None:
    if downloader.download(url, output_path):
        return meta_data
    return None


def download_ingredient_images(
        ingredient_vocab_path: str | Path,
        images_dir: str | Path,
        annotations_path: str | Path,
        images_per_ingredient: int = DEFAULT_IMAGES_PER_RECIPE,
        search_client: ImageSearchClient | None = None,
        downloader: ImageDownloader | None = None,
        request_delay: float = 0.2,  # 加快循环速度
) -> list[dict[str, object]]:
    if images_per_ingredient <= 0:
        raise ValueError("images_per_ingredient must be positive")

    ingredients = load_ingredient_vocab(ingredient_vocab_path)
    images_dir = Path(images_dir)
    annotations_path = Path(annotations_path)
    images_dir.mkdir(parents=True, exist_ok=True)
    annotations_path.parent.mkdir(parents=True, exist_ok=True)

    search_client = search_client or BingImageSearchClient()
    downloader = downloader or ValidatingImageDownloader()

    annotations: list[dict[str, object]] = []
    total = len(ingredients)

    print("\n==================================================")
    print(f"🚀 开始并发采集【单一生鲜食材】图片 (目标: {total} 类食材)")
    print("==================================================\n")

    # 核心加速点 3：开启多线程池
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as executor:
        for i, ingredient in enumerate(ingredients, 1):
            if not isinstance(ingredient, dict):
                continue
            name = str(ingredient.get("name", "")).strip()
            if not name:
                continue
            ingredient_index = int(ingredient.get("index", i - 1))
            keyword = build_search_keyword(name)

            print(f"[{i:03d}/{total}] 🔍 正在并发搜索: {name} ...")
            candidate_urls = search_client.search(keyword, limit=images_per_ingredient * 5)

            if not candidate_urls:
                print("    [!] 未找到可用图片链接，跳过。")
                continue

            safe_name = sanitize_filename_part(name)

            # 将所有任务丢进线程池并行下载
            future_to_url = {}
            for j, url in enumerate(candidate_urls):
                filename = f"ingredient_{ingredient_index:04d}_{safe_name}_{j:02d}.jpg"
                output_path = images_dir / filename
                meta_data = {
                    "image": str(output_path.resolve()),
                    "ingredient": name,
                    "ingredient_index": ingredient_index,
                    "source_url": url,
                }
                future = executor.submit(download_single_image_task, downloader, url, output_path, meta_data)
                future_to_url[future] = url

            saved_count = 0
            # 监听多线程完成情况，拿够图片就立刻切断当前食材的剩余下载任务
            for future in concurrent.futures.as_completed(future_to_url):
                if saved_count >= images_per_ingredient:
                    break  # 数量凑够了，直接跳出
                result = future.result()
                if result:
                    annotations.append(result)
                    saved_count += 1

            print(f"    ✅ 成功入库: {saved_count} 张 [{name}] 图片")

            if request_delay > 0:
                time.sleep(request_delay)

    annotations_path.write_text(json.dumps(annotations, ensure_ascii=False, indent=2), encoding="utf-8")
    return annotations


def parse_args(argv: Iterable[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Download raw ingredient images using Bing")
    parser.add_argument("--mode", choices=("ingredient", "recipe"), default="ingredient")
    parser.add_argument("--ingredient-vocab", type=Path, default=PROJECT_ROOT / "data" / "ingredient_vocab.json")
    parser.add_argument("--images-dir", type=Path, default=PROJECT_ROOT / "data" / "ingredient_images")
    parser.add_argument("--annotations-out", type=Path,
                        default=PROJECT_ROOT / "data" / "ingredient_train_annotations.json")
    parser.add_argument("--images-per-ingredient", type=int, default=DEFAULT_IMAGES_PER_RECIPE)
    parser.add_argument("--request-delay", type=float, default=0.2)
    return parser.parse_args(argv)


def main(argv: Iterable[str] | None = None) -> None:
    args = parse_args(argv)
    if args.mode == "ingredient":
        annotations = download_ingredient_images(
            ingredient_vocab_path=args.ingredient_vocab,
            images_dir=args.images_dir,
            annotations_path=args.annotations_out,
            images_per_ingredient=args.images_per_ingredient,
            request_delay=args.request_delay,
        )
        print(f"\n🎉 任务完成！共并发下载了 {len(annotations)} 张【单一生鲜食材】图片。")
        print(f"📁 训练标注表已保存至: {args.annotations_out}")


if __name__ == "__main__":
    main()