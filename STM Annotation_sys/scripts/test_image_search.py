# -*- coding: utf-8 -*-
"""图片搜索（文件名 + 日期）离屏回归测试。

用法:
  QT_QPA_PLATFORM=offscreen "python" ^
      scripts/test_image_search.py

覆盖:
  S1  文件名日期解析（YYYYMMDD 前缀；无日期 → 无效 QDate）
  S2  空条件 = 全部；无日期文件被排除
  S3  关键词子串过滤
  S4  多关键词 AND
  S5  大小写不敏感
  S6  日期区间过滤（闭区间）
  S7  结果项文本带标注状态，UserRole 存原始文件名
  S8  双击/跳转 → selected_image + Accepted
  M1  主窗口搜索按钮 / Ctrl+F 快捷键存在
  M2  open_image_search 跳转后浏览列表 = 搜索结果、定位到选中图
"""
import os
import sys
import time

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BASE)
os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')

PASS = []
FAIL = []


def check(name, condition, detail=''):
    if condition:
        PASS.append(name)
        print(f'  PASS  {name}')
    else:
        FAIL.append(f'{name} {detail}')
        print(f'  FAIL  {name}  {detail}')


from PyQt5.QtCore import QDate, Qt
from PyQt5.QtWidgets import QApplication, QDialog, QShortcut

app = QApplication.instance() or QApplication(sys.argv)

from views.widgets.image_search_dialog import ImageSearchDialog, filename_date

FILES = [
    '20230106-Au(111)_1_021a-001_Z.png',
    '20230106-Au(111)_1_021a-002_Z.png',
    '20210802-Pt(110)_2_005a-010_Z.png',
    '20231120-Au(100)_3_011c-002_Z.png',
    'no_date_file_Z.png',
]

ANNS = {
    '20230106-Au(111)_1_021a-001_Z.png': {
        'label': '好图片', 'bad_categories': []},
    '20230106-Au(111)_1_021a-002_Z.png': {
        'label': '图像模糊', 'bad_categories': ['图像模糊']},
}


class _FakeAnnotationManager:
    def __init__(self, anns):
        self.anns = anns

    def get_annotation(self, name):
        return self.anns.get(name)


def make_dialog(files=FILES, anns=None):
    return ImageSearchDialog(files, _FakeAnnotationManager(anns or {}))


# ======================================================================
print('\n[S] 对话框过滤逻辑')
check('S1a 日期解析', filename_date(FILES[0]) == QDate(2023, 1, 6),
      str(filename_date(FILES[0])))
check('S1b 无日期文件返回无效 QDate', not filename_date(FILES[4]).isValid())

dialog = make_dialog()
check('S0a 日期默认从 2021-01-01 开始',
      dialog.date_from.date() == QDate(2021, 1, 1),
      str(dialog.date_from.date()))
check('S0b 日期默认到今天',
      dialog.date_to.date() == QDate.currentDate(),
      str(dialog.date_to.date()))
check('S2 空条件过滤：无日期文件被排除，其余全部命中',
      dialog.results == sorted(FILES[:4]), str(dialog.results))

dialog.keyword_edit.setText('021a')
dialog.apply_filter()
check('S3 关键词子串过滤', dialog.results == FILES[:2], str(dialog.results))

dialog.keyword_edit.setText('Au(111) 002')
dialog.apply_filter()
check('S4 多关键词取交集',
      dialog.results == ['20230106-Au(111)_1_021a-002_Z.png'],
      str(dialog.results))

dialog.keyword_edit.setText('au(111)')
dialog.apply_filter()
check('S5 大小写不敏感', len(dialog.results) == 2, str(dialog.results))

dialog.keyword_edit.setText('')
dialog.date_from.setDate(QDate(2023, 1, 1))
dialog.date_to.setDate(QDate(2023, 6, 30))
dialog.apply_filter()
check('S6 日期闭区间过滤', dialog.results == FILES[:2], str(dialog.results))

# S7 标注状态显示
dialog2 = make_dialog(anns=ANNS)
dialog2.keyword_edit.setText('021a-001')
dialog2.apply_filter()
check('S7a 结果项文本带标注状态',
      dialog2.result_list.item(0).text().endswith('[好图片]'),
      dialog2.result_list.item(0).text())
check('S7b UserRole 存原始文件名',
      dialog2.result_list.item(0).data(Qt.UserRole) == FILES[0])

# S8 跳转
dialog2.result_list.setCurrentRow(0)
dialog2._jump()
check('S8 跳转记录选中图并接受对话框',
      dialog2.selected_image == FILES[0]
      and dialog2.result() == QDialog.Accepted,
      f'{dialog2.selected_image} result={dialog2.result()}')

# ======================================================================
print('\n[M] 主窗口集成')
from views import main_window as mw_module
from views.main_window import MainWindow

win = MainWindow()
win.hide()
app.processEvents()

check('M1a 搜索按钮存在', hasattr(win, 'search_btn') and win.search_btn.isVisible()
      or hasattr(win, 'search_btn'))
shortcuts = [s for s in win.findChildren(QShortcut)]
check('M1b Ctrl+F 快捷键已注册',
      any(s.key().toString().lower() == 'ctrl+f' for s in shortcuts),
      str([s.key().toString() for s in shortcuts]))


class _StubDialog:
    """替身：预设结果与选中项，绕过真实对话框。"""

    last_instance = None

    def __init__(self, image_files, annotation_manager=None, parent=None):
        self.results = [
            '20230106-Au(111)_1_021a-001_Z.png',
            '20230106-Au(111)_1_021a-002_Z.png',
        ]
        self.selected_image = self.results[1]
        _StubDialog.last_instance = self

    def exec_(self):
        return QDialog.Accepted


import views.widgets.image_search_dialog as isd_module
original_dialog = isd_module.ImageSearchDialog
isd_module.ImageSearchDialog = _StubDialog
try:
    target = '20230106-Au(111)_1_021a-002_Z.png'
    win.open_image_search()
    stub = _StubDialog.last_instance
    check('M2a 浏览列表 = 搜索结果', win.image_files == stub.results,
          str(win.image_files[:5]))
    check('M2b 当前图片定位到选中项', win.current_image_file == target,
          str(win.current_image_file))
    check('M2c 索引指向选中项',
          win.current_index == stub.results.index(target),
          str(win.current_index))
finally:
    isd_module.ImageSearchDialog = original_dialog

# 取消对话框不应改变浏览状态
class _CancelledDialog(_StubDialog):
    def exec_(self):
        return QDialog.Rejected


before_files = list(win.image_files)
isd_module.ImageSearchDialog = _CancelledDialog
try:
    win.open_image_search()
    check('M3 取消搜索不改变浏览列表', win.image_files == before_files)
finally:
    isd_module.ImageSearchDialog = original_dialog

# ======================================================================
print('\n' + '=' * 60)
print(f'PASS {len(PASS)} / {len(PASS) + len(FAIL)}')
if FAIL:
    print('FAILED:')
    for item in FAIL:
        print('  -', item)
    sys.exit(1)
print('ALL GREEN')
