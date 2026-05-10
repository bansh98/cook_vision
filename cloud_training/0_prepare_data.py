import os
import json

# 1. 你之前爬虫保存txt的根目录
TXT_DIR = r"E:\aaaschool\cookbook\result"

# 2. 我们要生成的 json 目标路径
OUT_JSON_PATH = r"E:\aaaschool\cookbook\camera\TinyRecipe-VLM\data\recipes.json"

def convert_txt_to_json():
    recipes_data = []
    recipe_id_counter = 1

    print(f"正在扫描目录: {TXT_DIR}")
    
    # 遍历 result 目录下的所有子文件夹（家常菜、烘焙等）和 txt 文件
    for root, dirs, files in os.walk(TXT_DIR):
        for file in files:
            if file.endswith(".txt"):
                filepath = os.path.join(root, file)
                # 从文件名中提取菜名 (去掉 .txt)
                recipe_name = os.path.splitext(file)[0]
                
                try:
                    with open(filepath, 'r', encoding='utf-8') as f:
                        text_content = f.read().strip()
                        
                    if text_content:
                        # 组装成模型需要的标准格式
                        recipes_data.append({
                            "id": f"recipe_{recipe_id_counter:04d}",
                            "name": recipe_name,
                            "text": text_content
                        })
                        recipe_id_counter += 1
                except Exception as e:
                    print(f"读取文件 {file} 失败: {e}")

    # 确保输出的 data 文件夹存在，如果没有就自动创建一个
    os.makedirs(os.path.dirname(OUT_JSON_PATH), exist_ok=True)

    # 将组装好的数据写入 JSON 文件
    with open(OUT_JSON_PATH, 'w', encoding='utf-8') as f:
        json.dump(recipes_data, f, ensure_ascii=False, indent=2)

    print(f"✅ 转换完成！共将 {len(recipes_data)} 个 TXT 食谱打包保存至: {OUT_JSON_PATH}")

if __name__ == "__main__":
    convert_txt_to_json()