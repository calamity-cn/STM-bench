# core/annotation_manager.py
import json
import os
from typing import Dict, List, Optional
from datetime import datetime
from config import Config
from utils.data_loader import DataLoader

class AnnotationManager:
    """标注管理器"""

    #: 不属于"坏图片"的主标签（坏图片的主标签是具体问题，如"图像模糊"）
    NON_BAD_LABELS = {'好图片', '不确定', '未分类', ''}

    #: 无用图像的主标签：不具有评判价值的图像（空白扫描、探针未进隧道、
    #: 纯噪声无表面信息等），既不是好图也不是可归因的坏图。
    #: 单独归档到 images/useless/，且**不进入模型训练集**。
    USELESS_LABEL = '无用图像'

    def __init__(self):
        self.data_loader = DataLoader()
        self.annotations = {}
        self.load_all_annotations()

    # ------------------------------------------------------------------
    # 标签归类（统计与报告共用的唯一口径）
    # ------------------------------------------------------------------
    @staticmethod
    def label_kind(ann: Optional[Dict]) -> str:
        """把一条标注归入五类之一。

        good / uncertain / uncategorized / useless / bad

        手动标注的坏图片主标签是具体问题（如"图像模糊"），自动标注的
        旧数据可能是"坏图片"——只要不是 好/不确定/未分类/无用 就算坏图。
        """
        label = ((ann or {}).get('label') or '').strip()
        if label == '好图片':
            return 'good'
        if label == '不确定':
            return 'uncertain'
        if label == AnnotationManager.USELESS_LABEL:
            return 'useless'
        if label in ('未分类', ''):
            return 'uncategorized'
        return 'bad'

    @staticmethod
    def bad_reasons_of(ann: Optional[Dict]) -> List[str]:
        """坏图片的具体原因列表：优先 bad_categories，其次主标签本身。

        主标签为"坏图片"但没有写原因时返回空列表（调用方自行归入
        "未注明原因"）。无用图像不是坏图，不返回原因。
        """
        ann = ann or {}
        cats = [c for c in (ann.get('bad_categories') or []) if c]
        if cats:
            return cats
        label = (ann.get('label') or '').strip()
        if label and label not in ('坏图片', AnnotationManager.USELESS_LABEL):
            return [label]
        return []

    @staticmethod
    def _read_annotation_file(file_path: str) -> Optional[Dict]:
        """读取单份标注文件，返回 dict；彻底读不出来返回 None。

        依次尝试常见编码。**必须包含 utf-8-sig**：Windows 上其他工具
        （记事本、部分编辑器/导出脚本）存 JSON 时会写入 UTF-8 BOM，
        而普通 utf-8 解出来首字符是 \\ufeff，json.load 直接抛
        JSONDecodeError；后续 gbk/latin-1 也解析不了，于是这份标注
        会被静默丢弃——跨电脑平移别人的标注结果时最容易踩这个坑。
        """
        encodings = ['utf-8-sig', 'utf-8', 'gbk', 'gb2312', 'latin-1', 'cp1252']
        for encoding in encodings:
            try:
                with open(file_path, 'r', encoding=encoding) as f:
                    return json.load(f)
            except (UnicodeDecodeError, json.JSONDecodeError):
                continue

        # 最后再试一次忽略错误（会破坏 BOM 之外的内容，仅作兜底）
        try:
            with open(file_path, 'r', encoding='utf-8-sig', errors='ignore') as f:
                return json.load(f)
        except Exception:
            return None

    def load_all_annotations(self):
        """加载所有标注

        文件名去掉 .json 后缀即为图片全名（**保留扩展名**），用它作为
        字典键，例如 20210802-xxx_Z.png.json -> '20210802-xxx_Z.png'。
        这与 main_window 里 current_image_file（图片全名）完全一致，
        所以按文件名查询稳定命中。
        """
        if not os.path.exists(Config.ANNOTATION_DIR):
            return

        ann_files = [f for f in os.listdir(Config.ANNOTATION_DIR)
                     if f.endswith('.json')]

        for ann_file in ann_files:
            try:
                file_path = os.path.join(Config.ANNOTATION_DIR, ann_file)
                data = self._read_annotation_file(file_path)
                if data is None:
                    print(f"加载标注错误 {ann_file}: 编码均无法解析，已跳过")
                    continue

                image_name = ann_file.replace('.json', '')
                self.annotations[image_name] = data
            except Exception as e:
                print(f"加载标注错误 {ann_file}: {e}")
    
    def get_annotation(self, image_filename: str) -> Optional[Dict]:
        """获取标注"""
        return self.annotations.get(image_filename)
    
    def save_annotation(self, image_filename: str, label: str, 
                       bad_categories: List[str] = None):
        """保存标注

        会先读入磁盘上已有的标注并合并，保留 instrument / molecule /
        metal 等附加字段——直接覆写会把这些信息抹掉（改分类、还原归档
        时都会触发保存）。
        """
        existing = None
        try:
            existing = self.data_loader.load_annotation(image_filename)
        except Exception:
            existing = None

        annotation = dict(existing) if existing else {}
        annotation.update({
            'image': image_filename,
            'label': label,
            'bad_categories': bad_categories if bad_categories is not None
                              else annotation.get('bad_categories', []),
            'timestamp': datetime.now().isoformat(),
            'annotator': annotation.get('annotator', 'user'),
        })

        self.annotations[image_filename] = annotation
        self.data_loader.save_annotation(image_filename, annotation)
        
        return annotation
    
    def get_statistics(self) -> Dict:
        """获取标注统计

        口径与报告一致（label_kind）：坏图片 = 主标签为具体问题的标注，
        不确定 / 无用图像单独计，不再把不确定错算进坏图。
        """
        total = len(self.annotations)
        good = uncertain = bad = uncategorized = useless = 0
        bad_categories: Dict[str, int] = {}

        for ann in self.annotations.values():
            kind = self.label_kind(ann)
            if kind == 'good':
                good += 1
            elif kind == 'uncertain':
                uncertain += 1
            elif kind == 'useless':
                useless += 1
            elif kind == 'uncategorized':
                uncategorized += 1
            else:
                bad += 1
                for cat in self.bad_reasons_of(ann) or ['未注明原因']:
                    bad_categories[cat] = bad_categories.get(cat, 0) + 1

        # 分母含已归档图片（good/ 与 bad/<类别>/），否则归档后
        # 进度条会显示成 405/14 这种倒退的假象。
        total_images = len(list(self.data_loader.iter_image_files()))
        return {
            'total': total,
            'good': good,
            'bad': bad,
            'uncertain': uncertain,
            'useless': useless,
            'uncategorized': uncategorized,
            'bad_categories': bad_categories,
            'annotation_rate': f"{total}/{total_images}"
        }

    def delete_annotation(self, image_filename: str) -> bool:
        """删除某张图片的标注（磁盘文件 + 内存记录）。

        用于人工复核时驳回自动标注：删掉后该图片视为未被标注过。
        """
        removed = True
        path = os.path.join(Config.ANNOTATION_DIR, f'{image_filename}.json')
        if os.path.isfile(path):
            try:
                os.remove(path)
            except OSError as error:
                print(f'删除标注文件失败 {path}: {error}')
                removed = False
        self.annotations.pop(image_filename, None)
        return removed

    def delete_all_annotations(self) -> tuple:
        """删除所有标注文件并清空当前标注记录"""
        if not os.path.exists(Config.ANNOTATION_DIR):
            self.annotations.clear()
            return True, '未找到标注数据'

        try:
            deleted_count = 0
            for file_name in os.listdir(Config.ANNOTATION_DIR):
                if file_name.endswith('.json'):
                    os.remove(os.path.join(Config.ANNOTATION_DIR, file_name))
                    deleted_count += 1
        except OSError as error:
            return False, f'删除标注文件失败: {error}'

        self.annotations.clear()
        if deleted_count:
            return True, '标注统计已删除'
        return True, '未找到标注数据'
    
    #: 训练特征缓存的落盘文件名（放在 Config.CACHE_DIR 下）
    TRAINING_CACHE_NAME = 'training_features.npz'

    def iter_labeled_images(self):
        """只遍历"已标注"的图片，返回 (文件名, 图片绝对路径)。

        训练只需要有标签的样本，没必要把几千张未标注图片逐个读图算特征。
        这里先用 `self.annotations` 的键做集合判断（纯内存操作），再按
        DataLoader 的原始顺序过滤，成本只有一次目录遍历，不读任何图像。
        """
        if not self.annotations:
            return
        for name, path in self.data_loader.iter_image_files():
            if name in self.annotations:
                yield name, path

    @staticmethod
    def _file_stamp(*paths) -> Optional[float]:
        """把若干文件的 mtime 合成一个版本戳；任一文件缺失返回 None。"""
        try:
            return float(sum(os.path.getmtime(p) for p in paths if p))
        except (OSError, TypeError):
            return None

    def get_training_data(self, progress_callback=None,
                          use_cache: bool = True,
                          binary: bool = False,
                          return_names: bool = False) -> tuple:
        """获取训练数据（只读已标注图片，并复用特征缓存）

        return_names: True 时额外返回每张图的文件名（与 features/labels
            一一对应），供时间外推划分（按文件名前 4 位取年份）等
            自定义划分实验使用。返回 (features, labels, names)。

        改动要点（相对旧实现"遍历全部图片再逐张过滤"）：

        1. **只遍历已标注图片**：`iter_labeled_images()` 先用标注字典的键
           过滤文件名，未标注图片连路径解析/读 JSON/读图都省掉。标注量远
           小于图片总量时，这一步就把工作量降了一个数量级。
        2. **特征磁盘缓存**：特征只取决于图片 + 参数 JSON，重标不改特征。
           用「图片 mtime + JSON mtime」做版本戳，命中就直接取缓存（
           `data/cache/training_features.npz`），只有新增/替换过的图片才
           真正读图计算。第二次训练起基本不用等特征提取。
        3. **归档透明**：图片路径仍由 DataLoader 解析，good/、bad/<类别>/
           里的图片不会漏。

        progress_callback: 可选，fn(已处理张数, 总张数)，每处理 20 张回调一次。
        use_cache: 传 False 可强制全量重算（排查特征问题时用）。
        binary: True 时启用**二元分类口径**——所有坏图合并成单一类别
            '坏图片'，不区分具体问题；'不确定' 的图片两类都不属于，跳过。
            特征与多分类完全相同，缓存共用。

        ⚠️ 无用图像（label == '无用图像'）**不进入训练集**：它们本身不具有
        评判价值（空白扫描、探针未进隧道等），当作训练样本只会给模型引入
        噪声、污染类别边界。它们依然会被归档到 images/useless/ 并在统计里
        单独计数，只是不作为特征-标签对参与训练。
        """
        import time

        from utils.feature_extractor import FeatureExtractor
        from utils.feature_cache import FeatureCache

        started = time.time()
        extractor = FeatureExtractor()

        cache = None
        if use_cache:
            cache_path = os.path.join(Config.CACHE_DIR, self.TRAINING_CACHE_NAME)
            cache = FeatureCache(
                cache_path, FeatureExtractor.FEATURE_SCHEMA_VERSION
            )

        # 已标注 + 非无用图像，才可能是训练样本（先算标签，再决定要不要读图）
        candidates = []
        for img_file, image_path in self.iter_labeled_images():
            ann = self.get_annotation(img_file)
            if not ann:
                continue
            if self.label_kind(ann) == 'useless':
                continue

            label = (ann.get('label') or '').strip()
            if binary:
                # 二元口径：只分好/坏，不判断坏在哪里；"不确定"不属于
                # 任何一类，跳过（避免把模糊样本硬塞进某一类）
                if label == '好图片':
                    train_label = '好图片'
                elif label and label not in ('不确定', '未分类'):
                    train_label = '坏图片'
                else:
                    continue
            elif label in ('好图片', '不确定'):
                train_label = label
            elif label in ('未分类', ''):
                # 标了但没给分类 → 没有监督信号，跳过
                continue
            else:
                # 坏图：优先用具体问题作为类别，旧数据回退到主标签
                bad_cats = [c for c in (ann.get('bad_categories') or []) if c]
                train_label = bad_cats[0] if bad_cats else label

            candidates.append((img_file, image_path, train_label))

        total = len(candidates)
        mode_note = '二元（好/坏）' if binary else '多分类'
        print(f'[训练数据] {mode_note}口径：已标注样本 {total} 张'
              f'（跳过未标注/无用/未分类图片）')
        if total == 0:
            if cache is not None:
                cache.save()
            return [], []

        features = []
        labels = []
        names = []
        hits = misses = skipped = 0

        for index, (img_file, image_path, train_label) in enumerate(candidates, start=1):
            if progress_callback is not None and (index % 20 == 0 or index == total):
                try:
                    progress_callback(index, total)
                except Exception as error:
                    print(f'[训练数据] 进度回调异常: {error}')

            json_file = self.data_loader.find_matching_json(img_file)
            if not json_file:
                skipped += 1
                continue
            json_path = self.data_loader.find_json_path(json_file)
            if not json_path:
                skipped += 1
                continue

            stamp = self._file_stamp(image_path, json_path)
            feat = cache.get(img_file, stamp) if cache is not None else None

            if feat is not None:
                hits += 1
            else:
                json_data = self.data_loader.load_json_data(json_file)
                if not json_data:
                    skipped += 1
                    continue
                feat = extractor.extract_features(json_data, image_path)
                if feat is None:
                    skipped += 1
                    continue
                misses += 1
                if cache is not None and stamp is not None:
                    cache.put(img_file, stamp, feat)

            features.append(feat)
            labels.append(train_label)
            if return_names:
                names.append(img_file)

        if cache is not None:
            cache.save()

        elapsed = time.time() - started
        print(
            f'[训练数据] 完成：{len(features)} 个样本，缓存命中 {hits} 张，'
            f'新提取 {misses} 张，跳过 {skipped} 张，耗时 {elapsed:.1f}s'
        )
        if return_names:
            return features, labels, names
        return features, labels