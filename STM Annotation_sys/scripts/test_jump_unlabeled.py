# -*- coding: utf-8 -*-
"""「跳到第一张未标注图片」离屏回归测试。

用法:
  QT_QPA_PLATFORM=offscreen "python" ^
      "scripts/test_jump_unlabeled.py"

覆盖:
  J1 前 100 张已标注 → 从 index 0 跳 → 第 101 张（index 100）
  J2 当前位置之前才有未标注 → 回头找到它
  J3 当前张本身未标注 → 停在原地（already）且提示"当前已是第一张"
  J4 全部已标注 → 提示弹窗、索引不变
  J5 空列表 → 提示"请先加载数据"
  J6 is_unlabeled 口径：有记录但 label 为空/未分类 → 仍未标注
  J7 按钮存在、文本/工具提示正确
  J8 语言切换后按钮文本更新
沙盒重定向 Config 数据目录；不打桩 load_current_image（用轻量替身）。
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

QBOX = {'last': None}
QMessageBox.information = staticmethod(
    lambda *a, **k: (QBOX.update(last=a[2] if len(a) > 2 else ''), 1)[1])
QMessageBox.warning = staticmethod(lambda *a, **k: 1)
QMessageBox.question = staticmethod(lambda *a, **k: QMessageBox.No)

app = QApplication.instance() or QApplication(sys.argv)

from views.main_window import MainWindow

PASS_COUNT = [0]
FAIL_COUNT = [0]


def check(name, cond, detail=''):
    if cond:
        PASS_COUNT[0] += 1
        print('[PASS] %s' % name)
    else:
        FAIL_COUNT[0] += 1
        print('[FAIL] %s  %s' % (name, detail))


win = MainWindow()
win.hide()

# 替身：跳转只改索引 + 刷新，不需要真正解码图片
# （保留 current_image_file 赋值，模拟 load_current_image 的关键副作用）
loads = []


def fake_load():
    if 0 <= win.current_index < len(win.image_files):
        win.current_image_file = win.image_files[win.current_index]
    loads.append(win.current_index)


win.load_current_image = fake_load
win.image_label.reset_view = lambda: None

NAMES = ['img_%03d.png' % i for i in range(1, 121)]
win.image_files = list(NAMES)


def ann_map(labeled_idx):
    """构造 {文件名: 标注}，labeled_idx 里的下标视为已标注（好图片）"""
    return {NAMES[i]: {'image': NAMES[i], 'label': '好图片',
                       'bad_categories': []} for i in labeled_idx}


def set_state(index, labeled_idx):
    win.annotation_manager.annotations = ann_map(labeled_idx)
    win.current_index = index
    loads.clear()
    QBOX['last'] = None


# ---------- J7: 按钮存在 ----------
check('J7a 按钮存在', hasattr(win, 'jump_unlabeled_btn'))
check('J7b 按钮文本', '跳到第一张未标注' in win.jump_unlabeled_btn.text(),
      win.jump_unlabeled_btn.text())
check('J7c 工具提示非空', bool(win.jump_unlabeled_btn.toolTip()))

# ---------- J1: 前 100 张已标注 → 跳到第 101 张 ----------
set_state(0, range(0, 100))
win.jump_to_first_unlabeled()
check('J1a 跳到 index 100（第 101 张）', win.current_index == 100,
      str(win.current_index))
check('J1b 当前文件名正确', win.current_image_file == NAMES[100],
      str(win.current_image_file))
check('J1c 触发了刷新', loads == [100], str(loads))
check('J1d 状态栏提示第 101 张',
      '101/120' in win.statusBar().currentMessage(),
      win.statusBar().currentMessage())

# ---------- J2: 未标注在当前位置之前 → 回头找 ----------
set_state(110, range(100, 120))   # 0..99 未标注，110 已标注
win.jump_to_first_unlabeled()
check('J2a 回头找到 index 0', win.current_index == 0, str(win.current_index))
check('J2b 文件名', win.current_image_file == NAMES[0],
      str(win.current_image_file))

# ---------- J3: 当前张本身未标注 → 原地 + 提示 ----------
set_state(100, range(0, 100))
win.jump_to_first_unlabeled()
check('J3a 停在原处', win.current_index == 100, str(win.current_index))
check('J3b 提示"当前已是第一张"',
      '当前已是第一张' in win.statusBar().currentMessage(),
      win.statusBar().currentMessage())
check('J3c 仍刷新了图片', loads == [100], str(loads))

# ---------- J4: 全部已标注 ----------
set_state(5, range(0, 120))
win.jump_to_first_unlabeled()
check('J4a 索引不变', win.current_index == 5, str(win.current_index))
check('J4b 弹出提示', QBOX['last'] is not None and '全部图片都已标注' in QBOX['last'],
      str(QBOX['last']))
check('J4c 未刷新图片', loads == [], str(loads))

# ---------- J5: 空列表 ----------
win.image_files = []
win.current_index = 0
loads.clear()
QBOX['last'] = None
win.jump_to_first_unlabeled()
check('J5a 弹出"请先加载数据"',
      QBOX['last'] is not None and '请先加载数据' in QBOX['last'],
      str(QBOX['last']))
check('J5b 不崩不改索引', win.current_index == 0)

# ---------- J6: label 为空 / 未分类 也算未标注 ----------
win.image_files = list(NAMES)
win.annotation_manager.annotations = {
    NAMES[0]: {'image': NAMES[0], 'label': '好图片'},
    NAMES[1]: {'image': NAMES[1], 'label': ''},
    NAMES[2]: {'image': NAMES[2], 'label': '未分类'},
}
win.current_index = 0
loads.clear()
win.jump_to_first_unlabeled()
check('J6a 空 label 视为未标注 → 跳到 index 1', win.current_index == 1,
      str(win.current_index))

# ---------- J8: 语言切换 ----------
win.language = 'en'
win.update_ui_language()
check('J8a 英文按钮文本',
      'Jump to First Unlabeled' in win.jump_unlabeled_btn.text(),
      win.jump_unlabeled_btn.text())
win.language = 'zh'
win.update_ui_language()
check('J8b 切回中文按钮文本',
      '跳到第一张未标注' in win.jump_unlabeled_btn.text(),
      win.jump_unlabeled_btn.text())

print('')
print('==== PASS %d / FAIL %d ====' % (PASS_COUNT[0], FAIL_COUNT[0]))
print('sandbox: %s' % SBX)
sys.exit(1 if FAIL_COUNT[0] else 0)
