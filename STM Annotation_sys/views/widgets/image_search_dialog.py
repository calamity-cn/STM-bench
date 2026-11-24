# views/widgets/image_search_dialog.py
"""图片搜索对话框：按文件名关键词 + 日期范围查找，双击直接跳转。

搜索范围是主窗口当前的浏览列表（含已归档图片），所以搜索结果天然
兼容归档——匹配到的图通过 find_image_path 一定能加载。

匹配规则：
* 关键词：文件名子串、不区分大小写；空格分隔多个关键词时取交集
  （如 `021a Au(111)` = 同时包含两段）。
* 日期：取文件名开头的 8 位日期（YYYYMMDD，本项目所有扫描图都带），
  落在 [从, 到] 区间内即命中。
"""
import re

from PyQt5.QtCore import Qt, QDate
from PyQt5.QtWidgets import (
    QDialog, QVBoxLayout, QHBoxLayout, QGridLayout, QLabel, QLineEdit,
    QDateEdit, QPushButton, QListWidget, QListWidgetItem, QFrame,
)

#: 文件名开头的 8 位日期（本项目文件名形如 20230106-Au(111)_1_021a-001_Z.png）
_DATE_RE = re.compile(r'(20\d{6})')


def filename_date(name: str) -> QDate:
    """从文件名解析日期；解析不出返回无效 QDate。"""
    match = _DATE_RE.search(name)
    if not match:
        return QDate()
    return QDate.fromString(match.group(1), 'yyyyMMdd')


class ImageSearchDialog(QDialog):
    """文件名 + 日期双条件搜索，选中的图通过 selected_image 返回。"""

    #: 结果列表最多展示这么多条（避免极端情况下一次性塞几十万行卡 UI）
    MAX_DISPLAY = 5000

    def __init__(self, image_files, annotation_manager=None, parent=None):
        super().__init__(parent)
        self.setWindowTitle('搜索图片 / Search Images')
        self.resize(720, 560)
        self.all_files = sorted(image_files or [])
        self.annotation_manager = annotation_manager
        self.results = list(self.all_files)
        self.selected_image = None

        layout = QVBoxLayout(self)
        layout.setSpacing(8)

        # ===== 条件区 =====
        grid = QGridLayout()
        grid.setHorizontalSpacing(6)
        grid.setVerticalSpacing(6)

        grid.addWidget(QLabel('文件名关键词 / Filename'), 0, 0)
        self.keyword_edit = QLineEdit()
        self.keyword_edit.setPlaceholderText(
            '子串匹配，空格分隔多个关键词（如: 021a Au(111)）')
        self.keyword_edit.setStyleSheet('padding: 5px;')
        self.keyword_edit.textChanged.connect(self.apply_filter)
        grid.addWidget(self.keyword_edit, 0, 1, 1, 3)

        grid.addWidget(QLabel('日期从 / From'), 1, 0)
        self.date_from = QDateEdit()
        self._setup_date_edit(self.date_from, QDate(2021, 1, 1))
        grid.addWidget(self.date_from, 1, 1)

        grid.addWidget(QLabel('到 / To'), 1, 2)
        self.date_to = QDateEdit()
        # 默认到"今天"：本项目的数据都在 2021 年之后
        self._setup_date_edit(self.date_to, QDate.currentDate())
        grid.addWidget(self.date_to, 1, 3)
        layout.addLayout(grid)

        # ===== 结果区 =====
        self.count_label = QLabel()
        self.count_label.setStyleSheet('color: #555; font-size: 12px;')
        layout.addWidget(self.count_label)

        self.result_list = QListWidget()
        self.result_list.setStyleSheet('font-size: 13px;')
        self.result_list.itemDoubleClicked.connect(self._jump)
        layout.addWidget(self.result_list, 1)

        # ===== 按钮区 =====
        btn_row = QHBoxLayout()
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
        layout.addLayout(btn_row)

        self._ready = True
        self.apply_filter()
        self.keyword_edit.setFocus()

    # ------------------------------------------------------------------
    def _setup_date_edit(self, edit: QDateEdit, default: QDate):
        edit.setCalendarPopup(True)
        edit.setDisplayFormat('yyyy-MM-dd')
        edit.setDate(default)
        edit.setMinimumDate(QDate(1990, 1, 1))
        edit.setMaximumDate(QDate(2099, 12, 31))
        edit.dateChanged.connect(lambda _date: self.apply_filter())

    def apply_filter(self):
        """按当前关键词 + 日期范围过滤（空条件 = 全部）。"""
        if not getattr(self, '_ready', False):
            return  # __init__ 还没建完控件（setDate 会触发 dateChanged）
        keyword = self.keyword_edit.text().strip().lower()
        tokens = keyword.split()
        date_from = self.date_from.date()
        date_to = self.date_to.date()

        results = []
        for name in self.all_files:
            lowered = name.lower()
            if any(token not in lowered for token in tokens):
                continue
            date = filename_date(name)
            if not date.isValid() or not (date_from <= date <= date_to):
                continue
            results.append(name)

        self.results = results
        self.result_list.clear()
        for name in results[:self.MAX_DISPLAY]:
            item = QListWidgetItem(self._display_text(name))
            item.setData(Qt.UserRole, name)
            self.result_list.addItem(item)

        overflow = '' if len(results) <= self.MAX_DISPLAY else \
            f'（仅显示前 {self.MAX_DISPLAY} 条，请缩小范围）'
        self.count_label.setText(f'共 {len(results)} 张 {overflow}')

        if self.result_list.count():
            self.result_list.setCurrentRow(0)

    def _display_text(self, name: str) -> str:
        """列表项文本：文件名 + 标注状态（无标注管理器时省略）。"""
        label = ''
        if self.annotation_manager is not None:
            ann = self.annotation_manager.get_annotation(name)
            if ann:
                label = f"  [{(ann.get('label') or '').strip() or '未分类'}]"
        return name + label

    # ------------------------------------------------------------------
    def _jump(self, *_args):
        """确认跳转：记录选中图片并以 Accepted 关闭对话框。"""
        item = self.result_list.currentItem()
        if item is None:
            return
        self.selected_image = item.data(Qt.UserRole)
        self.accept()
