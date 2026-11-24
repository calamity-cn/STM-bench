# -*- coding: utf-8 -*-
"""复核窗口「使用上次坏图片选项」按钮离屏回归测试。

用法:
  QT_QPA_PLATFORM=offscreen "python" ^
      "scripts/test_review_last_bad_options.py"

覆盖:
  B1 按钮存在、文本/提示正确、样式与主窗口同色（#795548）
  B2 无上次选项时 → 弹提示、勾选状态不变
  B3 有上次选项 → 勾选状态被完全套用（含覆盖当前已有勾选）
  B4 套用后预览文案同步更新 + 底部提示行显示反馈
  B5 保存坏图标签后 → 主窗口 last_bad_categories 被记录（跨窗口共享）
  B6 连续两张：第 2 张点按钮 → 复用第 1 张保存的选项
  B7 语言切换：主窗口切英文 → 复核窗口按钮文本变英文
  B8 框选顺序按 BAD_IMAGE_CATEGORIES 登记顺序，不受套用顺序影响
沙盒重定向 Config 数据目录，唯一名不清理。
"""
import os
import sys
import time

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BASE)
os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')

from PyQt5.QtWidgets import QApplication, QMessageBox

from config import Config

SBX = os.path.join(Config.BASE_DIR, '_sbx_%s' % time.strftime('%H%M%S'))
os.makedirs(SBX, exist_ok=True)
Config.IMAGE_DIR = SBX
Config.JSON_DIR = SBX
Config.ANNOTATION_DIR = SBX
Config.MODEL_DIR = SBX
Config.MODEL_PATH = os.path.join(SBX, 'model.pth')

QBOX = {'info': None, 'warn': None, 'question': None}
QMessageBox.information = staticmethod(
    lambda *a, **k: (QBOX.update(info=a[2] if len(a) > 2 else ''), 1)[1])
QMessageBox.warning = staticmethod(
    lambda *a, **k: (QBOX.update(warn=a[2] if len(a) > 2 else ''), 1)[1])
QMessageBox.question = staticmethod(lambda *a, **k: QMessageBox.No)

app = QApplication.instance() or QApplication(sys.argv)

import views.main_window as mw
from views.main_window import MainWindow
from views.widgets.auto_label_dialog import AutoLabelReviewDialog

PASS_COUNT = [0]
FAIL_COUNT = [0]


def check(name, cond, detail=''):
    if cond:
        PASS_COUNT[0] += 1
        print('[PASS] %s' % name)
    else:
        FAIL_COUNT[0] += 1
        print('[FAIL] %s  %s' % (name, detail))


RESULTS = [
    {'status': 'success', 'image': 'r1.png', 'label': '图像模糊',
     'confidence': 0.9, 'bad_categories': ['图像模糊']},
    {'status': 'success', 'image': 'r2.png', 'label': '不稳定',
     'confidence': 0.8, 'bad_categories': ['不稳定']},
    {'status': 'success', 'image': 'r3.png', 'label': '好图片',
     'confidence': 0.95, 'bad_categories': []},
]

win = MainWindow()
win.hide()
win.load_current_image = lambda: None
win.image_label.reset_view = lambda: None


def checked(dlg):
    return dlg.current_cats()


def new_review(results=None):
    dlg = AutoLabelReviewDialog(results if results is not None else RESULTS,
                                win)
    dlg.hide()
    return dlg


# ---------- B1: 按钮存在与外观 ----------
dlg = new_review()
check('B1a 按钮存在', hasattr(dlg, 'copy_bad_categories_btn'))
check('B1b 按钮文本含关键词',
      '使用上次坏图片选项' in dlg.copy_bad_categories_btn.text(),
      dlg.copy_bad_categories_btn.text())
check('B1c 与主窗口同色 #795548',
      '#795548' in dlg.copy_bad_categories_btn.styleSheet(),
      dlg.copy_bad_categories_btn.styleSheet())
check('B1d 有 toolTip', bool(dlg.copy_bad_categories_btn.toolTip()))
check('B1e 首张预勾选=模型预测', checked(dlg) == ['图像模糊'], str(checked(dlg)))

# ---------- B2: 无上次选项 ----------
win.last_bad_categories = []
QBOX['info'] = None
dlg.apply_last_bad_categories()
check('B2a 弹出提示', QBOX['info'] is not None and
      '暂无上次坏图片选项' in QBOX['info'], str(QBOX['info']))
check('B2b 勾选状态不变', checked(dlg) == ['图像模糊'], str(checked(dlg)))

# ---------- B3: 套用上次选项（覆盖已有勾选） ----------
win.last_bad_categories = ['不稳定', '噪音过大']
dlg.apply_last_bad_categories()
check('B3a 完全套用（原勾选被覆盖）',
      checked(dlg) == ['噪音过大', '不稳定'], str(checked(dlg)))
check('B3b 顺序按登记顺序',
      checked(dlg) == [c for c, _e in Config.BAD_IMAGE_CATEGORIES
                       if c in ('不稳定', '噪音过大')], str(checked(dlg)))

# ---------- B4: 预览与提示同步 ----------
check('B4a 预览已更新',
      dlg.save_preview.text() == '将保存为: 问题图片（噪音过大+不稳定）',
      dlg.save_preview.text())
check('B4b 底部提示显示已套用',
      '已套用上次坏图片选项' in dlg.hint_label.text(),
      dlg.hint_label.text())
check('B4c 翻页后提示恢复默认',
      (dlg.next_image(), '确认保存' in dlg.hint_label.text())[1],
      dlg.hint_label.text())

# ---------- B5: 保存坏图后主窗口记录 ----------
win.last_bad_categories = []
dlg2 = new_review([RESULTS[0]])
# 改为两个问题再保存
dlg2.tag_buttons['不稳定'].setChecked(True)
dlg2.on_save()
check('B5a 主窗口记录已更新',
      win.last_bad_categories == ['图像模糊', '不稳定'],
      str(win.last_bad_categories))

# ---------- B6: 下一张复用上一张保存的选项 ----------
dlg3 = new_review([RESULTS[1], RESULTS[2]])
check('B6a 第1张预勾选', checked(dlg3) == ['不稳定'], str(checked(dlg3)))
dlg3.on_save()          # 保存 → 记录 ['不稳定']
dlg3.apply_last_bad_categories()
check('B6b 第2张(好图片)套用后勾选', checked(dlg3) == ['不稳定'],
      str(checked(dlg3)))
check('B6c 预览变问题图片',
      '将保存为: 问题图片（不稳定）' == dlg3.save_preview.text(),
      dlg3.save_preview.text())
dlg3.on_save()
check('B6d 保存为坏图标签',
      dlg3.annotation_manager.annotations.get('r3.png', {}).get('label')
      == '不稳定',
      str(dlg3.annotation_manager.annotations.get('r3.png')))

# ---------- B7: 语言切换 ----------
win.switch_language(1)   # 英文
dlg4 = new_review([RESULTS[0]])
check('B7a 英文按钮文本',
      'Use Previous Bad Image Options' in dlg4.copy_bad_categories_btn.text(),
      dlg4.copy_bad_categories_btn.text())
check('B7b 模块级语言已同步', mw.get_ui_language() == 'en',
      mw.get_ui_language())
win.last_bad_categories = []
QBOX['info'] = None
dlg4.apply_last_bad_categories()
check('B7c 英文提示文案',
      QBOX['info'] is not None and 'No previous bad-image' in QBOX['info'],
      str(QBOX['info']))
win.switch_language(0)   # 切回中文
dlg5 = new_review([RESULTS[0]])
check('B7d 切回中文', mw.get_ui_language() == 'zh' and
      '使用上次坏图片选项' in dlg5.copy_bad_categories_btn.text(),
      dlg5.copy_bad_categories_btn.text())

# ---------- B8: 兼容无 parent 的构造 ----------
try:
    dlg6 = AutoLabelReviewDialog([RESULTS[0]], None)
    dlg6.hide()
    dlg6.apply_last_bad_categories()   # 不应抛异常
    check('B8a 无 parent 不崩', True)
except Exception as error:  # noqa: BLE001
    check('B8a 无 parent 不崩', False, repr(error))

print('')
print('==== PASS %d / FAIL %d ====' % (PASS_COUNT[0], FAIL_COUNT[0]))
print('sandbox: %s' % SBX)
sys.exit(1 if FAIL_COUNT[0] else 0)
