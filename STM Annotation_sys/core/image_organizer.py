# core/image_organizer.py
"""图片分类归档：把已确定分类的图片移动到对应的类别文件夹。

规则
----
- 好图片           -> data/images/good/
- 坏图片（按具体问题）-> data/images/bad/<类别英文名>/
    例如 不稳定 -> data/images/bad/unstable/
- 坏图片有多个问题时 -> data/images/bad/<标签1>+<标签2>/
    例如 图像模糊 + 不稳定 -> data/images/bad/blurry_image+unstable/
    标签按 Config.BAD_IMAGE_CATEGORIES 的登记顺序拼接，保证同一组合
    只对应一个目录（"模糊+不稳定" 与 "不稳定+模糊" 不会分裂成两个）。
- 无用图像         -> data/images/useless/
    不具有评判价值的图像（空白扫描、探针未进隧道、纯噪声无表面信息等）。
    与 good/ 并列的**独立顶层目录**，不与真正的坏图混在 bad/ 下；
    也不进入模型训练集。
- 不确定           -> 留在原文件夹，不移动（等待后续进一步区分）
- 未分类           -> 留在原文件夹，不移动

图片是"移动"（shutil.move）而非复制：归档后父目录里不再残留该图片，
所以重复执行是幂等的，不会产生重复副本。

JSON 同步归档（2026-09-30 起）
-----------------------------
json 与图片**同构归档**：图片搬到 images/<相对目录>/，对应的 json
就搬到 json_dir/<同一个相对目录>/，两侧目录名完全一致，做到同文件夹
内图片与 json 一一对应。对应关系按文件名 stem：图片去掉扩展名、若以
`_Z` 结尾再去掉 `_Z`，与 json 去掉扩展名后相等。

json 是"跟随移动"的次要文件：某张图片的 json 缺失/搬不动时**不会**
影响图片本身的归档结果（记入 json_failed，便于事后核对）。

CSV 同步归档（2026-09-30 起）
-----------------------------
csv（SXM 导出的逐张数值数据）用**完全相同**的口径跟随图片归档：
图片搬到 images/<相对目录>/，对应的 csv 就搬到 csv/<同一个相对目录>/。

对应关系比 json 更直接：图片 `<stem>.png` ↔ csv `<stem>.csv`，
**stem 完全相同**（含结尾 `_Z`），只换扩展名。

⚠️ csv 是**可选**配套目录：`csv/` 不存在时整块同步静默跳过，
不影响任何现有行为。默认位置 = 与 images 同级的 `csv/` 目录。
csv 目录里的**非 .csv 文件**（如 sxm_z_metadata.json 全局元数据索引）
一律不碰，始终留在顶层。

标注文件 data/annotations/*.json 自始至终不动——它们按图片全名
扁平存放，分类信息与物理位置解耦。
"""

import os
import shutil
from typing import Dict, List, Optional, Tuple

from config import Config


class ImageOrganizer:
    """把标注完成的图片归档到好/坏类别子文件夹（json 同步归档）。"""

    #: 无需移动的分类
    KEEP_IN_PLACE = {'不确定', '未分类'}

    #: 无用图像的目标子目录名（与 good/ 并列）
    USELESS_DIR_NAME = 'useless'

    #: 无用图像的主标签（与 AnnotationManager.USELESS_LABEL 保持一致；
    #: 这里重复定义是为了避免 core 模块间的循环导入）
    USELESS_LABEL = '无用图像'

    #: 组合目录内多个标签之间的连接符（文件系统安全字符）
    COMBO_SEP = '+'

    #: 类别登记顺序（决定组合目录名里标签的排列顺序）
    CATEGORY_ORDER = [zh for zh, _en in Config.BAD_IMAGE_CATEGORIES]

    #: 英文目录名 -> 中文类别名（用于把已归档目录里的图片还原成标注）
    ENGLISH_TO_CHINESE = {en: zh for zh, en in Config.BAD_IMAGE_CATEGORIES}
    CHINESE_TO_ENGLISH = dict(Config.BAD_IMAGE_CATEGORIES)

    def __init__(self, image_dir: Optional[str] = None,
                 json_dir: Optional[str] = None,
                 csv_dir: Optional[str] = None):
        self.image_dir = image_dir or Config.IMAGE_DIR
        self.json_dir = json_dir or Config.JSON_DIR
        # csv 是**可选**配套目录：默认取 images 的同级 csv/。
        # 用同级推导（而不是直接读 Config.CSV_DIR）是为了让沙盒测试
        # 自动落在沙盒里——沙盒没有 csv/ 目录时整块同步静默跳过。
        if csv_dir is not None:
            self.csv_dir = csv_dir
        else:
            self.csv_dir = os.path.join(
                os.path.dirname(os.path.abspath(self.image_dir)), 'csv')
        self.moved: List[Tuple[str, str]] = []
        self.skipped: List[Tuple[str, str]] = []
        self.failed: List[Tuple[str, str]] = []
        self.already: List[Tuple[str, str]] = []
        #: json / csv 同步搬运的记账（不参与主流程成败判定）
        self.json_moved: List[Tuple[str, str]] = []
        self.json_failed: List[Tuple[str, str]] = []
        self.csv_moved: List[Tuple[str, str]] = []
        self.csv_failed: List[Tuple[str, str]] = []
        self._created_dirs = set()
        self._json_index: Optional[Dict[str, str]] = None
        self._csv_index: Optional[Dict[str, str]] = None

    # ------------------------------------------------------------------
    # JSON 对应关系
    # ------------------------------------------------------------------
    @staticmethod
    def image_to_json_name(image_name: str) -> str:
        """图片文件名 -> 对应 json 文件名（按 stem 严格对应）。

        20210817-...-005_Z.png -> 20210817-...-005.json
        xxx.png                -> xxx.json
        """
        stem = os.path.splitext(image_name)[0]
        if stem.endswith('_Z'):
            stem = stem[:-2]
        return stem + '.json'

    @staticmethod
    def image_to_csv_name(image_name: str) -> str:
        """图片文件名 -> 对应 csv 文件名（stem 完全相同，只换扩展名）。

        20210817-...-005_Z.png -> 20210817-...-005_Z.csv
        xxx.png                -> xxx.csv

        ⚠️ 与 json 不同：json 的 stem 要去掉结尾 `_Z`，csv 的**不去**。
        """
        return os.path.splitext(image_name)[0] + '.csv'

    def _build_csv_index(self) -> Dict[str, str]:
        """扫描 csv 树，建 {csv 文件名: 绝对路径}（顶层 + 归档子目录）。"""
        index: Dict[str, str] = {}
        if not os.path.isdir(self.csv_dir):
            return index
        for current, _dirs, files in os.walk(self.csv_dir):
            for entry in files:
                if entry.lower().endswith('.csv'):
                    index.setdefault(entry, os.path.join(current, entry))
        self._csv_index = index
        return index

    def _move_csv(self, image_name: str, target_dir: str):
        """把图片对应的 csv 搬到与图片同构的 csv 子目录。

        csv 目录不存在（没导出过 csv 数据）时整块静默跳过。
        """
        if not os.path.isdir(self.csv_dir):
            return
        csv_name = self.image_to_csv_name(image_name)
        index = self._csv_index if self._csv_index is not None \
            else self._build_csv_index()

        source = index.get(csv_name)
        if source is None:
            candidate = os.path.join(self.csv_dir, csv_name)
            if os.path.isfile(candidate):
                source = candidate
            else:
                self.csv_failed.append((csv_name, '未找到对应 csv'))
                return

        csv_target_dir = self._mirror_subdir(self.csv_dir, target_dir)
        target = os.path.join(csv_target_dir, csv_name)
        if os.path.abspath(source) == os.path.abspath(target):
            return                      # 已在位，幂等
        if os.path.isfile(target):
            return                      # 目标已有同名，幂等

        self._ensure_dir(csv_target_dir)
        try:
            shutil.move(source, target)
        except Exception as error:  # noqa: BLE001 - csv 失败不影响图片归档
            self.csv_failed.append((csv_name, str(error)))
            return
        index[csv_name] = target
        self.csv_moved.append((csv_name, csv_target_dir))

    def _mirror_subdir(self, root: str, image_target_dir: str) -> str:
        """图片目标目录 -> 某个配套根目录（json / csv）下的同构目录。

        <image_root>/good            -> <root>/good
        <image_root>/bad/unstable    -> <root>/bad/unstable
        """
        try:
            rel = os.path.relpath(image_target_dir, self.image_dir)
        except ValueError:
            rel = os.path.basename(image_target_dir)
        if rel.startswith('..'):
            rel = os.path.basename(image_target_dir)
        return os.path.join(root, rel)

    def _mirror_json_dir(self, image_target_dir: str) -> str:
        """图片目标目录 -> json 侧同构目录。"""
        return self._mirror_subdir(self.json_dir, image_target_dir)

    def _mirror_csv_dir(self, image_target_dir: str) -> str:
        """图片目标目录 -> csv 侧同构目录。"""
        return self._mirror_subdir(self.csv_dir, image_target_dir)

    def _attach_sidecars(self, image_name: str, target_dir: str):
        """图片搬成功后，把配套的 json / csv 一并搬到同构目录。"""
        self._move_json(image_name, target_dir)
        self._move_csv(image_name, target_dir)

    def _build_json_index(self) -> Dict[str, str]:
        """扫描 json 树，建 {json 文件名: 绝对路径}（顶层 + 归档子目录）。"""
        index: Dict[str, str] = {}
        if not os.path.isdir(self.json_dir):
            return index
        for current, _dirs, files in os.walk(self.json_dir):
            for entry in files:
                if entry.endswith('.json'):
                    index.setdefault(entry, os.path.join(current, entry))
        self._json_index = index
        return index

    def _move_json(self, image_name: str, target_dir: str):
        """把图片对应的 json 搬到与图片同构的 json 子目录。"""
        json_name = self.image_to_json_name(image_name)
        index = self._json_index if self._json_index is not None \
            else self._build_json_index()

        source = index.get(json_name)
        if source is None:
            # 顶层再兜一次（索引可能是旧快照）
            candidate = os.path.join(self.json_dir, json_name)
            if os.path.isfile(candidate):
                source = candidate
            else:
                self.json_failed.append((json_name, '未找到对应 json'))
                return

        json_target_dir = self._mirror_json_dir(target_dir)
        target = os.path.join(json_target_dir, json_name)
        if os.path.abspath(source) == os.path.abspath(target):
            return                      # 已在位，幂等
        if os.path.isfile(target):
            return                      # 目标已有同名，幂等

        self._ensure_dir(json_target_dir)
        try:
            shutil.move(source, target)
        except Exception as error:  # noqa: BLE001 - json 失败不影响图片归档
            self.json_failed.append((json_name, str(error)))
            return
        index[json_name] = target
        self.json_moved.append((json_name, json_target_dir))

    # ------------------------------------------------------------------
    # 路径
    # ------------------------------------------------------------------
    def target_dir_for(self, label: str,
                       bad_categories: Optional[List[str]] = None) -> Optional[str]:
        """返回某条标注应归档到的目录；返回 None 表示留在原处。

        坏图片按其**全部**问题标签归档，多个标签拼成组合目录名，
        顺序固定（Config.BAD_IMAGE_CATEGORIES 的登记顺序），因此
        "模糊+不稳定" 与 "不稳定+模糊" 会落到同一个目录。

        无用图像归到与 good/ 并列的 useless/（独立目录，不与坏图混放）。
        """
        if not label or label in self.KEEP_IN_PLACE:
            return None

        if label == '好图片':
            return self.good_dir()

        if label == self.USELESS_LABEL:
            return self.useless_dir()

        # 坏图片：收集全部具体问题作为组合标签
        categories = self.normalize_categories(bad_categories, label)
        if not categories:
            return None

        return self.bad_combo_dir(categories)

    @classmethod
    def normalize_categories(cls, bad_categories: Optional[List[str]],
                             label: str = '') -> List[str]:
        """把标注里的问题标签整理成去重、按登记顺序排好的列表。

        - 过滤空值与非坏图类别（好图片/不确定/未分类）
        - 去重
        - 按 CATEGORY_ORDER 排序（未登记的类别排在最后，保持稳定）
        - 若列表为空但主标签本身是个坏图类别，用主标签兜底
        """
        raw = [c for c in (bad_categories or []) if c]
        if not raw and label and label not in cls.KEEP_IN_PLACE and label != '好图片':
            raw = [label]

        seen = []
        for category in raw:
            if category in cls.KEEP_IN_PLACE or category == '好图片':
                continue
            if category not in seen:
                seen.append(category)

        def sort_key(category: str) -> Tuple[int, str]:
            try:
                return (cls.CATEGORY_ORDER.index(category), '')
            except ValueError:
                return (len(cls.CATEGORY_ORDER), str(category))

        return sorted(seen, key=sort_key)

    def good_dir(self) -> str:
        return os.path.join(self.image_dir, 'good')

    def useless_dir(self) -> str:
        """无用图像的归档目录（与 good/ 并列的独立顶层目录）。"""
        return os.path.join(self.image_dir, self.USELESS_DIR_NAME)

    def bad_root_dir(self) -> str:
        return os.path.join(self.image_dir, 'bad')

    def bad_combo_dir(self, categories: List[str]) -> str:
        """坏图片组合目录：bad/<英文名1>+<英文名2>/。

        单标签时退化为 bad/<英文名>/，与旧版布局完全一致。
        """
        folders = [self.category_folder_name(c) for c in categories]
        folder = self.COMBO_SEP.join(folders) if folders else 'other'
        return os.path.join(self.bad_root_dir(), folder)

    def bad_category_dir(self, category: str) -> str:
        """坏图片单类别目录（保留给旧调用方）。"""
        return self.bad_combo_dir([category])

    @classmethod
    def category_folder_name(cls, category: str) -> str:
        """中文类别名 -> 目录名；未登记的类别做安全化处理。"""
        for zh, en in Config.BAD_IMAGE_CATEGORIES:
            if zh == category:
                return en
        return cls._sanitize(category)

    @staticmethod
    def _sanitize(name: str) -> str:
        keep = []
        for ch in str(name):
            if ch.isalnum() or ch in ('-', '_', '.'):
                keep.append(ch)
            elif ch.isspace():
                keep.append('_')
        safe = ''.join(keep).strip('._')
        return safe or 'other'

    # ------------------------------------------------------------------
    # 归档
    # ------------------------------------------------------------------
    def organize(self, annotations: Dict[str, Dict],
                 dry_run: bool = False) -> Dict:
        """按标注把图片归档。

        参数
        ----
        annotations : {图片文件名: 标注字典}
        dry_run     : True 时只统计不真正移动文件
        """
        self.moved = []
        self.skipped = []
        self.failed = []
        self.already = []
        self.json_moved = []
        self.json_failed = []
        self.csv_moved = []
        self.csv_failed = []
        self._created_dirs = set()

        plan: Dict[str, List[str]] = {}

        for image_name, annotation in annotations.items():
            label = (annotation or {}).get('label', '')
            bad_categories = (annotation or {}).get('bad_categories') or []

            target_dir = self.target_dir_for(label, bad_categories)
            if target_dir is None:
                self.skipped.append((image_name, label or '未分类'))
                continue

            source_path = os.path.join(self.image_dir, image_name)
            if not os.path.isfile(source_path):
                # 可能已经归档过了：原处没有，但目标目录里有 —— 这是幂等，不是失败
                archived_path = os.path.join(target_dir, image_name)
                if os.path.isfile(archived_path):
                    self.already.append((image_name, target_dir))
                    if not dry_run:
                        self._attach_sidecars(image_name, target_dir)
                    continue
                self.failed.append((image_name, '原图不存在'))
                continue

            if not dry_run:
                self._ensure_dir(target_dir)
                target_path = os.path.join(target_dir, image_name)
                try:
                    shutil.move(source_path, target_path)
                except Exception as error:  # noqa: BLE001 - 单张失败不影响整体
                    self.failed.append((image_name, str(error)))
                    continue
                # 图片搬成功后，json / csv 跟随搬到同构目录
                self._attach_sidecars(image_name, target_dir)

            self.moved.append((image_name, target_dir))
            plan.setdefault(target_dir, []).append(image_name)

        return {
            'dry_run': dry_run,
            'moved': len(self.moved),
            'skipped': len(self.skipped),
            'failed': len(self.failed),
            'already': len(self.already),
            'json_moved': len(self.json_moved),
            'json_failed': len(self.json_failed),
            'csv_moved': len(self.csv_moved),
            'csv_failed': len(self.csv_failed),
            'plan': plan,
            'moved_list': list(self.moved),
            'skipped_list': list(self.skipped),
            'failed_list': list(self.failed),
            'already_list': list(self.already),
            'json_moved_list': list(self.json_moved),
            'json_failed_list': list(self.json_failed),
            'csv_moved_list': list(self.csv_moved),
            'csv_failed_list': list(self.csv_failed),
        }

    @classmethod
    def parse_combo_folder(cls, folder_name: str) -> List[str]:
        """把组合目录名拆回中文类别列表。

        'blurry_image+unstable' -> ['图像模糊', '不稳定']
        'unstable'              -> ['不稳定']
        未登记的目录名原样返回（去连接符），交由上层决定如何处理。
        """
        parts = [p for p in str(folder_name).split(cls.COMBO_SEP) if p]
        categories: List[str] = []
        for part in parts:
            chinese = cls.ENGLISH_TO_CHINESE.get(part, part)
            if chinese not in categories:
                categories.append(chinese)
        return cls.normalize_categories(categories)

    def iter_bad_folders(self) -> List[Tuple[str, List[str]]]:
        """列出 bad/ 下实际存在的 (目录路径, 推断出的中文类别列表)。

        直接扫描磁盘而不是套用配置表，这样组合目录、以及以后手动
        新增的目录都能被还原逻辑正确识别。
        """
        found: List[Tuple[str, List[str]]] = []
        bad_root = self.bad_root_dir()
        if not os.path.isdir(bad_root):
            return found
        for folder in sorted(os.listdir(bad_root)):
            folder_path = os.path.join(bad_root, folder)
            if not os.path.isdir(folder_path):
                continue
            found.append((folder_path, self.parse_combo_folder(folder)))
        return found

    def restore_from_folders(self) -> Dict:
        """把 good/ 与 bad/<组合>/ 里的图片移回原目录，并推断分类。

        返回 {'restored': {图片名: (标签, [类别])}, 'failed': [...]}
        图片回到原目录后，程序下次"加载数据"就能重新看到它们。
        推断出的"标签"取组合里的第一个类别（与训练标签的取法一致）。

        json 同步还原回 json 顶层，保持"图片在哪 json 在哪"的对应关系；
        csv（若存在）同样还原回 csv 顶层。
        """
        restored: Dict[str, Tuple[str, List[str]]] = {}
        failed: List[Tuple[str, str]] = []
        json_restored: List[str] = []
        csv_restored: List[str] = []

        pairs: List[Tuple[str, str, List[str]]] = [
            (self.good_dir(), '好图片', []),
            (self.useless_dir(), self.USELESS_LABEL, []),
        ]
        for folder_path, categories in self.iter_bad_folders():
            label = categories[0] if categories else '未分类'
            pairs.append((folder_path, label, categories))

        for folder, label, bad_categories in pairs:
            if not os.path.isdir(folder):
                continue
            for entry in sorted(os.listdir(folder)):
                source_path = os.path.join(folder, entry)
                if not os.path.isfile(source_path):
                    continue
                target_path = os.path.join(self.image_dir, entry)
                if os.path.exists(target_path):
                    failed.append((entry, '原目录已存在同名图片'))
                    continue
                try:
                    shutil.move(source_path, target_path)
                except Exception as error:  # noqa: BLE001
                    failed.append((entry, str(error)))
                    continue
                restored[entry] = (label, list(bad_categories))
                if self._restore_json(entry, folder):
                    json_restored.append(self.image_to_json_name(entry))
                if self._restore_csv(entry, folder):
                    csv_restored.append(self.image_to_csv_name(entry))

        return {'restored': restored, 'failed': failed,
                'json_restored': json_restored,
                'csv_restored': csv_restored}

    def _restore_json(self, image_name: str, image_now_dir: str) -> bool:
        """把 json 从镜像子目录搬回 json 顶层（与图片还原同步）。"""
        json_name = self.image_to_json_name(image_name)
        mirror_dir = self._mirror_json_dir(image_now_dir)
        source = os.path.join(mirror_dir, json_name)
        if not os.path.isfile(source):
            # 兜底：全树搜索一次（目录结构被手工改动过时）
            for current, _dirs, files in os.walk(self.json_dir):
                if json_name in files:
                    source = os.path.join(current, json_name)
                    break
            else:
                return False
        target = os.path.join(self.json_dir, json_name)
        if os.path.abspath(source) == os.path.abspath(target):
            return True
        if os.path.isfile(target):
            return True
        try:
            shutil.move(source, target)
        except Exception as error:  # noqa: BLE001
            self.json_failed.append((json_name, str(error)))
            return False
        return True

    def _restore_csv(self, image_name: str, image_now_dir: str) -> bool:
        """把 csv 从镜像子目录搬回 csv 顶层（与图片还原同步）。

        csv 目录不存在时静默跳过，返回 False。
        """
        if not os.path.isdir(self.csv_dir):
            return False
        csv_name = self.image_to_csv_name(image_name)
        mirror_dir = self._mirror_subdir(self.csv_dir, image_now_dir)
        source = os.path.join(mirror_dir, csv_name)
        if not os.path.isfile(source):
            # 兜底：全树搜索一次（目录结构被手工改动过时）
            for current, _dirs, files in os.walk(self.csv_dir):
                if csv_name in files:
                    source = os.path.join(current, csv_name)
                    break
            else:
                return False
        target = os.path.join(self.csv_dir, csv_name)
        if os.path.abspath(source) == os.path.abspath(target):
            return True
        if os.path.isfile(target):
            return True
        try:
            shutil.move(source, target)
        except Exception as error:  # noqa: BLE001
            self.csv_failed.append((csv_name, str(error)))
            return False
        return True

    def count_archived(self) -> Dict[str, int]:
        """统计各归档目录中当前的图片数量（用于界面展示）。"""
        counts: Dict[str, int] = {}
        good_dir = self.good_dir()
        if os.path.isdir(good_dir):
            counts[good_dir] = self._count_images(good_dir)

        useless_dir = self.useless_dir()
        if os.path.isdir(useless_dir):
            counts[useless_dir] = self._count_images(useless_dir)

        bad_root = self.bad_root_dir()
        if os.path.isdir(bad_root):
            for folder in sorted(os.listdir(bad_root)):
                folder_path = os.path.join(bad_root, folder)
                if os.path.isdir(folder_path):
                    counts[folder_path] = self._count_images(folder_path)
        return counts

    @staticmethod
    def _count_images(folder: str) -> int:
        return sum(
            1 for entry in os.listdir(folder)
            if any(entry.lower().endswith(ext) for ext in Config.IMAGE_EXTENSIONS)
        )

    def _relative_dir(self, path: str) -> str:
        """把绝对目录转成相对图片根目录的展示路径（统一用 /）。"""
        try:
            rel = os.path.relpath(path, self.image_dir)
        except ValueError:
            return path
        if rel.startswith('..'):
            return path
        return rel.replace(os.sep, '/')

    def _ensure_dir(self, path: str):
        if path in self._created_dirs:
            return
        os.makedirs(path, exist_ok=True)
        self._created_dirs.add(path)

    # ------------------------------------------------------------------
    # 报告
    # ------------------------------------------------------------------
    def build_plan_text(self, result: Dict) -> str:
        """把归档结果整理成可读的文本清单。"""
        lines: List[str] = []
        plan = result.get('plan') or {}

        if plan:
            lines.append(f'📁 归档目录分布（共 {len(plan)} 个目录）:')
            for target_dir, names in sorted(
                    plan.items(), key=lambda kv: (-len(kv[1]), kv[0])):
                shown = self._relative_dir(target_dir)
                basename = os.path.basename(target_dir)
                if self.COMBO_SEP in basename:
                    shown += '   ⚑ 多问题组合'
                elif basename == self.USELESS_DIR_NAME:
                    shown += '   🚫 无评判价值（不进训练集）'
                lines.append(f'   {shown}  ←  {len(names)} 张')

        if result.get('skipped_list'):
            by_label: Dict[str, int] = {}
            for _, label in result['skipped_list']:
                by_label[label] = by_label.get(label, 0) + 1
            lines.append('')
            lines.append('⏸️ 留在原处（等待后续进一步区分）:')
            for label, count in sorted(by_label.items(), key=lambda kv: -kv[1]):
                lines.append(f'   {label}: {count} 张')

        if result.get('already_list'):
            lines.append('')
            lines.append(f'↩️ 已在归档目录中（无需重复移动）: '
                         f'{len(result["already_list"])} 张')

        # ⚠️ json_moved 是**整数计数**（不是列表）；明细列表是 json_moved_list
        json_moved_count = result.get('json_moved')
        if json_moved_count is None:
            json_moved_count = len(result.get('json_moved_list') or [])
        if json_moved_count:
            lines.append('')
            lines.append(f'🗂️ 同步归档 json: {json_moved_count} 个'
                         f'（与图片同目录一一对应）')

        # ⚠️ 同样是整数计数（不要对 int 用 len）
        csv_moved_count = result.get('csv_moved')
        if csv_moved_count is None:
            csv_moved_count = len(result.get('csv_moved_list') or [])
        if csv_moved_count:
            lines.append('')
            lines.append(f'📊 同步归档 csv: {csv_moved_count} 个'
                         f'（与图片同目录一一对应）')

        if result.get('csv_failed_list'):
            lines.append('')
            lines.append(f'⚠️ csv 未能同步: {len(result["csv_failed_list"])} 个'
                         f'（图片已归档，csv 留在原处）')

        if result.get('json_failed_list'):
            lines.append('')
            lines.append(f'⚠️ json 未能同步: {len(result["json_failed_list"])} 个'
                         f'（图片已归档，json 留在原处）')
            for name, reason in result['json_failed_list'][:10]:
                lines.append(f'   {name}: {reason}')
            if len(result['json_failed_list']) > 10:
                lines.append(f'   ... 其余 {len(result["json_failed_list"]) - 10} 个省略')

        if result.get('failed_list'):
            lines.append('')
            lines.append(f'⚠️ 处理失败: {len(result["failed_list"])} 张')
            for name, reason in result['failed_list'][:10]:
                lines.append(f'   {name}: {reason}')
            if len(result['failed_list']) > 10:
                lines.append(f'   ... 其余 {len(result["failed_list"]) - 10} 张省略')

        return '\n'.join(lines)

    # ------------------------------------------------------------------
    # HTML 报告
    # ------------------------------------------------------------------
    def build_html_report(self, result: Dict,
                          output_path: Optional[str] = None) -> str:
        """生成归档结果的可视化 HTML 报告（每个目录一组缩略图）。

        参数
        ----
        result      : organize() 的返回值
        output_path : 输出路径；留空则自动写到 data/reports/ 下

        返回写入的文件路径。
        """
        import html as _html
        import time as _time

        plan: Dict[str, List[str]] = result.get('plan') or {}
        if not output_path:
            report_dir = getattr(Config, 'REPORT_DIR', None) or os.path.join(
                os.path.dirname(self.image_dir), 'reports')
            os.makedirs(report_dir, exist_ok=True)
            stamp = _time.strftime('%Y%m%d_%H%M%S')
            prefix = 'archive_preview' if result.get('dry_run') else 'archive_report'
            output_path = os.path.join(report_dir, f'{prefix}_{stamp}.html')

        report_dir = os.path.dirname(os.path.abspath(output_path))
        total = sum(len(v) for v in plan.values())
        skipped_list = result.get('skipped_list') or []
        failed_list = result.get('failed_list') or []
        already_list = result.get('already_list') or []

        parts: List[str] = []
        parts.append("""<!DOCTYPE html>
<html lang="zh-CN"><head><meta charset="utf-8">
<title>图片归档报告</title>
<style>
*{box-sizing:border-box}
body{margin:0;padding:24px;font-family:-apple-system,"Segoe UI","Microsoft YaHei",sans-serif;
  background:#F7F7F5;color:#23303B;font-size:14px;line-height:1.6}
h1{font-size:20px;font-weight:600;margin:0 0 6px}
.sub{color:#6B7A87;font-size:13px;margin-bottom:20px}
.kpis{display:flex;gap:12px;flex-wrap:wrap;margin-bottom:26px}
.kpi{background:#fff;border:1px solid #E3E5E2;border-radius:10px;padding:12px 18px;min-width:120px}
.kpi b{display:block;font-size:22px;font-weight:600;color:#1D9E75}
.kpi.warn b{color:#BA7517}
.kpi.err b{color:#A32D2D}
.kpi span{color:#6B7A87;font-size:12px}
h2{font-size:15px;font-weight:600;margin:26px 0 10px;padding-bottom:6px;border-bottom:1px solid #E3E5E2}
h2 .cnt{color:#6B7A87;font-weight:400;font-size:13px}
h2 .tag{display:inline-block;margin-left:8px;padding:1px 8px;border-radius:9px;
  background:#EEEDFE;color:#534AB7;font-size:11px;font-weight:400;vertical-align:1px}
.grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(120px,1fr));gap:10px}
.card{background:#fff;border:1px solid #E3E5E2;border-radius:8px;overflow:hidden}
.card img{width:100%;height:106px;object-fit:cover;display:block;background:#EEF1EF}
.card p{margin:0;padding:5px 7px;font-size:11px;color:#6B7A87;word-break:break-all;line-height:1.4}
ul{margin:8px 0;padding-left:20px}
li{color:#6B7A87;font-size:13px}
</style></head><body>""")

        title = '图片归档预演报告（未实际移动）' if result.get('dry_run') else '图片归档报告'
        parts.append(f'<h1>{title}</h1>')
        parts.append(
            f'<div class="sub">生成时间 {_time.strftime("%Y-%m-%d %H:%M:%S")} · '
            f'图片目录 {_html.escape(self.image_dir)}</div>')

        parts.append('<div class="kpis">')
        parts.append(f'<div class="kpi"><b>{len(plan)}</b><span>归档目录数</span></div>')
        parts.append(f'<div class="kpi"><b>{total}</b><span>已归档图片</span></div>')
        parts.append(f'<div class="kpi warn"><b>{len(skipped_list)}</b>'
                     f'<span>留在原处</span></div>')
        if already_list:
            parts.append(f'<div class="kpi"><b>{len(already_list)}</b>'
                         f'<span>已在归档目录</span></div>')
        if failed_list:
            parts.append(f'<div class="kpi err"><b>{len(failed_list)}</b>'
                         f'<span>处理失败</span></div>')
        parts.append('</div>')

        for target_dir, names in sorted(plan.items(), key=lambda kv: (-len(kv[1]), kv[0])):
            folder = os.path.basename(target_dir)
            shown = self._relative_dir(target_dir)
            is_combo = self.COMBO_SEP in folder
            tag = '<span class="tag">多问题组合</span>' if is_combo else ''
            parts.append(f'<h2>{_html.escape(shown)}'
                         f'<span class="cnt"> · {len(names)} 张</span>{tag}</h2>')
            parts.append('<div class="grid">')
            for name in sorted(names):
                image_path = os.path.join(target_dir, name)
                rel = os.path.relpath(image_path, report_dir).replace(os.sep, '/')
                parts.append(
                    f'<div class="card"><img src="{_html.escape(rel)}" loading="lazy" '
                    f'alt="{_html.escape(name)}">'
                    f'<p>{_html.escape(name)}</p></div>')
            parts.append('</div>')

        if skipped_list:
            by_label: Dict[str, int] = {}
            for _, label in skipped_list:
                by_label[label] = by_label.get(label, 0) + 1
            parts.append('<h2>留在原处，未移动</h2><ul>')
            for label, count in sorted(by_label.items(), key=lambda kv: -kv[1]):
                parts.append(f'<li>{_html.escape(str(label))}: {count} 张</li>')
            parts.append('</ul>')

        if failed_list:
            parts.append('<h2>处理失败</h2><ul>')
            for name, reason in failed_list:
                parts.append(f'<li>{_html.escape(str(name))}: '
                             f'{_html.escape(str(reason))}</li>')
            parts.append('</ul>')

        parts.append('</body></html>')

        with open(output_path, 'w', encoding='utf-8') as handle:
            handle.write('\n'.join(parts))
        return output_path
