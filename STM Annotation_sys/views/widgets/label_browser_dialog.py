# views/widgets/label_browser_dialog.py
"""按标签浏览图片对话框：勾选标签 → 只列出已判断为该标签的图片。

与 image_search_dialog（Ctrl+F 按文件名/日期搜）互补：这里按**标注内容**
筛选，专门看某一类图，比如"所有图像模糊的图"或"模糊+噪音的组合"。

标签来源（AnnotationManager.annotations 内存数据，全库有效）：
* 主标签五类：好图片 / 不确定 / 无用图像 / 未分类 / 坏图片（未注明原因）
* 坏图原因：bad_reasons_of() 展开的基础原因（图像模糊、噪音过大、不稳定…），
  计数为"包含该原因的图数"（模糊+噪音 的图同时计入两个原因）。

两种匹配模式（针对坏图原因勾选）：
* 包含模式（默认）：图片的原因与勾选原因有交集即命中——勾"图像模糊"
  能看到所有含模糊的图（包括 模糊+噪音 组合）。
* 精确组合模式：图片的原因集合与勾选集合完全一致——勾"图像模糊"+
  "噪音过大" 只看恰好标了这两个原因的图。

跳转行为与搜索对话框一致：结果列表回填主窗口浏览列表，双击直接跳。
"""
from collections import Counter

from PyQt5.QtCore import Qt
from PyQt5.QtWidgets import (
    QDialog, QVBoxLayout, QHBoxLayout, QLabel, QLineEdit, QPushButton,
    QListWidget, QListWidgetItem, QRadioButton, QSplitter, QFrame, QWidget,
)

from core.annotation_manager import AnnotationManager

#: 主标签 → 显示名（kind 键与 label_kind() 返回值一致）
_KIND_ITEMS = [
    ('kind:good', '好图片'),
    ('kind:uncertain', '不确定'),
    ('kind:useless', '无用图像'),
    ('kind:uncategorized', '未分类'),
    ('kind:bad_noreason', '坏图片（未注明原因）'),
]


class LabelBrowserDialog(QDialog):
    """勾选标签 → 实时列出命中的图片，双击/跳转按钮回传选中项。"""

    MAX_DISPLAY = 5000

    def __init__(self, annotation_manager, parent=None):
        super().__init__(parent)
        self.setWindowTitle('按标签浏览 / Browse by Label')
        self.resize(900, 600)
        self.annotation_manager = annotation_manager
        self.results = []
        self.selected_image = None
        self._ready = False

        self.annotations = dict(
            getattr(annotation_manager, 'annotations', None) or {})
        self._collect_labels()

        root = QVBoxLayout(self)
        root.setSpacing(8)

        splitter = QSplitter(Qt.Horizontal)
        splitter.addWidget(self._build_label_panel())
        splitter.addWidget(self._build_result_panel())
        splitter.setStretchFactor(0, 0)
        splitter.setStretchFactor(1, 1)
        splitter.setSizes([300, 600])
        root.addWidget(splitter, 1)

        # ===== 按钮区 =====
        btn_row = QHBoxLayout()
        self.count_label = QLabel()
        self.count_label.setStyleSheet('color: #555; font-size: 12px;')
        btn_row.addWidget(self.count_label)
        btn_row.addStretch(1)
        self.jump_btn = QPushButton('跳转到选中图片 / Go')
        self.jump_btn.setStyleSheet(
            'background-color: #1976D2; color: white; padding: 7px 18px; '
            'border-radius: 3px; font-weight: bold;')
        self.jump_btn.clicked.connect(self._jump)
        btn_row.addWidget(self.jump_btn)
        close_btn = QPushButton('关闭 / Close')
        close_btn.clicked.connect(self.reject)
        btn_row.addWidget(close_btn)
        root.addLayout(btn_row)

        self._ready = True
        self.apply_filter()

    # ------------------------------------------------------------------
    # 数据收集
    # ------------------------------------------------------------------
    def _collect_labels(self):
        """扫描全部标注，统计：各原因的包含图数、主标签类别图数。"""
        self.reason_counts = Counter()
        for ann in self.annotations.values():
            kind = AnnotationManager.label_kind(ann)
            if kind == 'bad':
                reasons = set(AnnotationManager.bad_reasons_of(ann))
                for reason in reasons:
                    self.reason_counts[reason] += 1
        self._kind_counts = Counter()
        for ann in self.annotations.values():
            self._kind_counts[AnnotationManager.label_kind(ann)] += 1

    def _build_label_panel(self) -> QWidget:
        panel = QWidget()
        layout = QVBoxLayout(panel)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(6)

        tip = QLabel('勾选要查看的标签（可多选）：')
        tip.setStyleSheet('font-weight: bold;')
        layout.addWidget(tip)

        self.label_list = QListWidget()
        self.label_list.setStyleSheet('font-size: 13px;')

        def add_group(title):
            sep = QListWidgetItem(f'—— {title} ——')
            sep.setFlags(Qt.NoItemFlags)
            self.label_list.addItem(sep)

        add_group('主标签')
        for key, display in _KIND_ITEMS:
            if key == 'kind:bad_noreason':
                text = f'{display}  ({self._bad_without_reason_count()})'
            else:
                kind_key = key[len('kind:'):]
                text = f'{display}  ({self._kind_counts.get(kind_key, 0)})'
            self._add_check_item(text, key)

        add_group('坏图原因（含组合中的原因）')
        for reason, count in self.reason_counts.most_common():
            self._add_check_item(f'{reason}  ({count})', f'reason:{reason}')

        self.label_list.itemChanged.connect(self._on_selection_changed)
        layout.addWidget(self.label_list, 1)

        mode_title = QLabel('坏图原因匹配模式：')
        mode_title.setStyleSheet('font-weight: bold;')
        layout.addWidget(mode_title)
        self.include_mode_btn = QRadioButton(
            '包含所选原因（选模糊=含 模糊+噪音 组合）')
        self.include_mode_btn.setChecked(True)
        self.include_mode_btn.toggled.connect(self._on_selection_changed)
        layout.addWidget(self.include_mode_btn)
        self.exact_mode_btn = QRadioButton(
            '精确匹配组合（勾模糊+噪音=只看两者组合）')
        self.exact_mode_btn.toggled.connect(self._on_selection_changed)
        layout.addWidget(self.exact_mode_btn)

        return panel

    def _bad_without_reason_count(self) -> int:
        """主标签是"坏图片"但没写任何原因的图数。"""
        count = 0
        for ann in self.annotations.values():
            if (AnnotationManager.label_kind(ann) == 'bad'
                    and not AnnotationManager.bad_reasons_of(ann)):
                count += 1
        return count

    def _add_check_item(self, text: str, key: str):
        item = QListWidgetItem(text)
        item.setData(Qt.UserRole, key)
        item.setFlags(item.flags() | Qt.ItemIsUserCheckable)
        item.setCheckState(Qt.Unchecked)
        self.label_list.addItem(item)

    def _build_result_panel(self) -> QWidget:
        panel = QWidget()
        layout = QVBoxLayout(panel)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(6)
        header = QLabel('匹配结果（双击跳转）：')
        header.setStyleSheet('font-weight: bold;')
        layout.addWidget(header)
        self.result_list = QListWidget()
        self.result_list.setStyleSheet('font-size: 13px;')
        self.result_list.itemDoubleClicked.connect(self._jump)
        layout.addWidget(self.result_list, 1)
        return panel

    # ------------------------------------------------------------------
    # 过滤
    # ------------------------------------------------------------------
    def _selected_keys(self):
        selected = set()
        for index in range(self.label_list.count()):
            item = self.label_list.item(index)
            if item.checkState() == Qt.Checked:
                selected.add(item.data(Qt.UserRole))
        return selected

    def _on_selection_changed(self, *_args):
        self.apply_filter()

    def apply_filter(self):
        """按勾选标签 + 匹配模式实时过滤全部已标注图片。"""
        if not getattr(self, '_ready', False):
            return
        selected = self._selected_keys()
        selected_reasons = {key[len('reason:'):] for key in selected
                            if key.startswith('reason:')}
        exact = self.exact_mode_btn.isChecked()
        no_reason_selected = 'kind:bad_noreason' in selected

        results = []
        for name, ann in self.annotations.items():
            kind = AnnotationManager.label_kind(ann)
            if kind == 'bad':
                reasons = set(AnnotationManager.bad_reasons_of(ann))
                if not reasons:
                    hit = no_reason_selected
                else:
                    hit = 'kind:bad' in selected
                    if not hit and selected_reasons:
                        if exact:
                            hit = reasons == selected_reasons
                        else:
                            hit = bool(reasons & selected_reasons)
            else:
                hit = f'kind:{kind}' in selected
            if hit:
                results.append(name)

        results.sort()
        self.results = results
        self.result_list.clear()
        for name in results[:self.MAX_DISPLAY]:
            item = QListWidgetItem(self._display_text(name))
            item.setData(Qt.UserRole, name)
            self.result_list.addItem(item)
        overflow = '' if len(results) <= self.MAX_DISPLAY else \
            f'（仅显示前 {self.MAX_DISPLAY} 条）'
        self.count_label.setText(f'共 {len(results)} 张 {overflow}')
        if self.result_list.count():
            self.result_list.setCurrentRow(0)

    def _display_text(self, name: str) -> str:
        ann = self.annotations.get(name) or {}
        kind = AnnotationManager.label_kind(ann)
        reasons = AnnotationManager.bad_reasons_of(ann)
        if reasons:
            tag = '+'.join(sorted(reasons))
        elif kind == 'useless':
            tag = '无用图像'
        elif kind == 'good':
            tag = '好图片'
        elif kind == 'uncertain':
            tag = '不确定'
        elif kind == 'uncategorized':
            tag = '未分类'
        else:
            tag = '坏图片（未注明原因）'
        return f'{name}  [{tag}]'

    # ------------------------------------------------------------------
    def _jump(self, *_args):
        item = self.result_list.currentItem()
        if item is None:
            return
        self.selected_image = item.data(Qt.UserRole)
        self.accept()
