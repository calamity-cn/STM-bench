# utils/data_loader.py
import os
import json
import numpy as np
from typing import List, Dict, Tuple, Optional
import random
from config import Config

class DataLoader:
    """数据加载器 - 支持随机选择和精确匹配"""
    
    def __init__(self):
        self.image_dir = Config.IMAGE_DIR
        self.json_dir = Config.JSON_DIR
        self.annotation_dir = Config.ANNOTATION_DIR
        self.cache = {}
        self.loaded_files = []
        self.image_json_map = {}
        self._json_path_cache = {}
        
    def load_image_file_list(self) -> List[str]:
        """获取所有图像文件列表"""
        if not os.path.exists(self.image_dir):
            return []
        files = [f for f in os.listdir(self.image_dir) 
                if any(f.lower().endswith(ext) for ext in Config.IMAGE_EXTENSIONS)]
        self.loaded_files = files
        return files

    # ------------------------------------------------------------------
    # 图片实际位置解析（归档后图片会移到 good/ 或 bad/<类别>/ 子目录）
    # ------------------------------------------------------------------
    #: 归档子目录：good/、useless/ 与 bad/（bad 下还有一层类别目录）。
    #: json 侧使用**完全相同的结构**（2026-09-30 起），所以同一套
    #: 子目录名对两者都适用。
    #: 不含 useless/ 时，归档到无用图像目录的图片会"消失"、比例尺读不到、
    #: 训练/统计漏样本。
    ARCHIVE_SUBDIRS = ('good', 'useless', 'bad')

    #: 兼容旧调用方
    JSON_ARCHIVE_SUBDIRS = ARCHIVE_SUBDIRS

    def _archive_roots(self) -> List[str]:
        return [os.path.join(self.image_dir, sub) for sub in self.ARCHIVE_SUBDIRS]

    def _json_archive_roots(self) -> List[str]:
        return [os.path.join(self.json_dir, sub) for sub in self.ARCHIVE_SUBDIRS]

    def iter_image_files(self, recursive: bool = True):
        """遍历所有图片的 (文件名, 绝对路径)。

        recursive=True 时连同 good/ 与 bad/<类别>/ 里的已归档图片一起返回。
        图片名在项目内唯一，所以调用方只需按文件名继续处理。
        """
        seen = set()
        if not os.path.isdir(self.image_dir):
            return

        for entry in sorted(os.listdir(self.image_dir)):
            full = os.path.join(self.image_dir, entry)
            if os.path.isfile(full) and any(
                    entry.lower().endswith(ext) for ext in Config.IMAGE_EXTENSIONS):
                seen.add(entry)
                yield entry, full

        if not recursive:
            return

        for root in self._archive_roots():
            if not os.path.isdir(root):
                continue
            for current, _dirs, files in os.walk(root):
                for entry in sorted(files):
                    if not any(entry.lower().endswith(ext)
                               for ext in Config.IMAGE_EXTENSIONS):
                        continue
                    if entry in seen:
                        continue
                    seen.add(entry)
                    yield entry, os.path.join(current, entry)

    def find_image_path(self, image_filename: str) -> Optional[str]:
        """在顶层与归档子目录中定位图片，返回绝对路径。

        归档（好图片→good/、坏图片→bad/<类别>/）之后，仅靠
        IMAGE_DIR/文件名 已找不到图片；本方法让归档对统计和训练透明：
        调用方拿到的路径始终有效，无需关心图片是否被移动过。
        """
        if not image_filename:
            return None

        direct = os.path.join(self.image_dir, image_filename)
        if os.path.isfile(direct):
            return direct

        for root in self._archive_roots():
            if not os.path.isdir(root):
                continue
            for current, _dirs, files in os.walk(root):
                if image_filename in files:
                    return os.path.join(current, image_filename)
        return None
    
    def load_json_file_list(self) -> List[str]:
        """获取所有JSON文件列表（含归档子目录，返回文件名）。

        json 与图片同构归档（json/good/、json/bad/<类别>/），所以这里
        必须递归收集，否则归档后 json 会"消失"、训练样本静默变少。
        文件名在项目内唯一，调用方只需按文件名继续处理。
        """
        if not os.path.exists(self.json_dir):
            return []
        found: List[str] = []
        for current, _dirs, files in os.walk(self.json_dir):
            for entry in sorted(files):
                if entry.endswith('.json'):
                    found.append(entry)
        return found

    def build_image_json_mapping(self) -> Dict[str, str]:
        """构建图片到JSON的精确映射

        遍历范围含归档子目录（json 侧的 good/、bad/<类别>/）：图片被
        归档后 json 会同步搬到同构目录，仍能精确匹配到，否则训练/预测
        会因找不到 JSON 而丢掉这些样本。

        匹配策略：**先精确（文件名去扩展名 == 图片名去扩展名）**，只有
        精确匹配全失败时才回退到宽松匹配，避免"模糊匹配抢走精确答案"。
        """
        image_files = [name for name, _path in self.iter_image_files()]
        json_files = self.load_json_file_list()

        # 预建索引：stem -> [json 文件名]（精确匹配 O(1)）
        json_by_stem: Dict[str, List[str]] = {}
        for jf in json_files:
            json_by_stem.setdefault(os.path.splitext(jf)[0], []).append(jf)

        mapping = {}

        for img_file in image_files:
            base_name = os.path.splitext(img_file)[0]

            # 1. 精确匹配（含图片名带 _Z 后缀的常见情况）
            candidates_name = [base_name]
            if base_name.endswith('_Z'):
                candidates_name.append(base_name[:-2])
            matched_json = next(
                (json_by_stem[c][0] for c in candidates_name
                 if json_by_stem.get(c)),
                None)

            # 2. 部分匹配（仅在精确匹配失败时启用）
            if not matched_json:
                for jf in json_files:
                    jf_base = os.path.splitext(jf)[0]
                    if base_name in jf_base or jf_base in base_name:
                        matched_json = jf
                        break

            # 3. 去掉常见后缀匹配
            if not matched_json:
                base_name_clean = base_name
                for suffix in ['_afterSA', '_beforeSA', '_RT', '_LT', '_001', '_002', '_003']:
                    if base_name_clean.endswith(suffix):
                        base_name_clean = base_name_clean[:-len(suffix)]
                        break

                for jf in json_files:
                    jf_base = os.path.splitext(jf)[0]
                    if base_name_clean in jf_base:
                        matched_json = jf
                        break

            if matched_json:
                mapping[img_file] = matched_json

        self.image_json_map = mapping
        return mapping
    
    def get_random_images(self, count: int, seed: int = None) -> List[str]:
        """随机获取指定数量的图片"""
        all_images = self.load_image_file_list()
        
        if not all_images:
            return []
        
        if seed is not None:
            random.seed(seed)
        
        if count >= len(all_images):
            return all_images.copy()
        
        return random.sample(all_images, count)
    
    def get_random_images_with_json(self, count: int = None, seed: int = None) -> List[Dict]:
        """随机获取图片及其对应的JSON文件"""
        self.build_image_json_mapping()
        
        valid_images = list(self.image_json_map.keys())
        
        if not valid_images:
            print("警告: 没有找到匹配的JSON文件")
            return []
        
        if seed is not None:
            random.seed(seed)
        
        if count is None or count >= len(valid_images):
            selected_images = valid_images.copy()
        else:
            selected_images = random.sample(valid_images, count)
        
        result = []
        for img_file in selected_images:
            json_file = self.image_json_map[img_file]
            # json 与图片同构归档，路径必须走解析（可能在子目录里）
            json_path = self.find_json_path(json_file) or os.path.join(
                self.json_dir, json_file)
            image_path = self.find_image_path(img_file) or os.path.join(
                self.image_dir, img_file)

            json_data = None
            try:
                with open(json_path, 'r', encoding='utf-8') as f:
                    json_data = json.load(f)
            except Exception as e:
                print(f"加载JSON失败 {json_file}: {e}")
            
            annotation = self.load_annotation(img_file)
            
            result.append({
                'image_filename': img_file,
                'image_path': image_path,
                'json_filename': json_file,
                'json_path': json_path,
                'json_data': json_data,
                'annotation': annotation,
                'is_annotated': annotation is not None
            })
        
        return result
    
    def find_matching_json(self, image_filename: str) -> Optional[str]:
        """查找匹配的JSON文件"""
        if not self.image_json_map:
            self.build_image_json_mapping()
        return self.image_json_map.get(image_filename)
    
    def find_json_path(self, json_filename: str) -> Optional[str]:
        """定位 json 的实际路径（顶层或归档子目录），返回绝对路径。

        json 与图片同构归档后，仅靠 JSON_DIR/文件名 已找不到文件；
        本方法让归档对特征提取/训练透明。结果按文件名缓存，避免在
        批量循环里反复 os.walk。
        """
        if not json_filename:
            return None

        cached = self._json_path_cache.get(json_filename)
        if cached and os.path.isfile(cached):
            return cached

        direct = os.path.join(self.json_dir, json_filename)
        if os.path.isfile(direct):
            self._json_path_cache[json_filename] = direct
            return direct

        for root in self._json_archive_roots():
            if not os.path.isdir(root):
                continue
            for current, _dirs, files in os.walk(root):
                if json_filename in files:
                    found = os.path.join(current, json_filename)
                    self._json_path_cache[json_filename] = found
                    return found
        return None

    def load_json_data(self, json_filename: str) -> Optional[Dict]:
        """加载JSON数据（自动兼容归档子目录与 BOM/GBK 编码）"""
        json_path = self.find_json_path(json_filename)
        if not json_path:
            print(f"加载JSON错误 {json_filename}: 文件未找到")
            return None
        data = self._read_json_file(json_path)
        if data is None:
            print(f"加载JSON错误 {json_filename}: 编码均无法解析")
        return data
    
    @staticmethod
    def _read_json_file(file_path: str) -> Optional[Dict]:
        """读取 JSON，依次尝试常见编码（含 utf-8-sig）。

        必须带 utf-8-sig：Windows 上别的工具写出的 JSON 可能带 UTF-8 BOM，
        普通 utf-8 读取会因首字符 \\ufeff 直接 JSONDecodeError。
        """
        encodings = ['utf-8-sig', 'utf-8', 'gbk', 'gb2312', 'latin-1', 'cp1252']
        for encoding in encodings:
            try:
                with open(file_path, 'r', encoding=encoding) as f:
                    return json.load(f)
            except (UnicodeDecodeError, json.JSONDecodeError):
                continue
        try:
            with open(file_path, 'r', encoding='utf-8-sig', errors='ignore') as f:
                return json.load(f)
        except Exception:
            return None

    def load_annotation(self, image_filename: str) -> Optional[Dict]:
        """加载标注数据

        标注文件 = ANNOTATION_DIR/<图片全名>.json（图片名**含扩展名**），
        这样不同电脑之间平移标注结果时，只要文件名对得上就能直接命中。
        """
        ann_file = os.path.join(self.annotation_dir, f"{image_filename}.json")
        if not os.path.isfile(ann_file):
            return None
        return self._read_json_file(ann_file)
    
    def save_annotation(self, image_filename: str, annotation: Dict):
        """保存标注数据"""
        ann_file = os.path.join(self.annotation_dir, f"{image_filename}.json")
        with open(ann_file, 'w', encoding='utf-8') as f:
            json.dump(annotation, f, indent=2, ensure_ascii=False)
    
    def get_mapping_statistics(self) -> Dict:
        """获取映射统计信息"""
        if not self.image_json_map:
            self.build_image_json_mapping()
        
        total_images = len(self.load_image_file_list())
        matched = len(self.image_json_map)
        
        return {
            'total_images': total_images,
            'matched_jsons': matched,
            'unmatched': total_images - matched,
            'match_rate': matched / total_images if total_images > 0 else 0
        }