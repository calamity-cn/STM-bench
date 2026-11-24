# -*- coding: utf-8 -*-
"""复核窗口「一键通过剩余全部自动标注」离屏回归测试。

用法:
  QT_QPA_PLATFORM=offscreen "python" ^
      "scripts/test_review_pass_all.py"

覆盖:
  P1 按钮存在、文本/toolTip 正确、颜色明显区别于保存/删除
  P2 必须在两次确认都点 Yes 后才执行；第一次 No → 不保存
  P3 第二次 No → 不保存（验证"多确认一次"真的生效）
  P4 两次 Yes → 全部保存（剩余张数、落盘 json、计数、进入汇总）
  P5 当前张按界面勾选状态保存（而非模型预测）；其余按各自预测保存
  P6 当前张标签被清空 → 跳过该张（保持未标注），其余仍保存
  P7 一图多问题 → bad_categories 完整落盘
  P8 已到最后一张（无待复核）→ 提示、不弹确认
  P9 汇总文案含"一键通过"执行结果
  P10 保存失败不中断（继续下一张、计入失败数）—— 用只对某张抛错的 manager 验证
沙盒重定向 Config 数据目录，唯一名不清理。
"""
import os
import sys
import json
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

# 确认框答案队列 + 记录调用参数
ANSWER_QUEUE = []
ASKED = []        # 收集 (标题, 正文)
INFO_BOXES = []


def fake_question(*args, **kwargs):
    # 兼容 question(parent, title, text, ...) 与 question(title, text, ...)
    title = args[1] if len(args) > 1 else ''
    text = args[2] if len(args) > 2 else ''
    ASKED.append((title, text))
    if ANSWER_QUEUE:
        return ANSWER_QUEUE.pop(0)
    return QMessageBox.No


QMessageBox.question = staticmethod(fake_question)
QMessageBox.information = staticmethod(
    lambda *a, **k: (INFO_BOXES.append(a[2] if len(a) > 2 else ''), 1)[1])
QMessageBox.warning = staticmethod(
    lambda *a, **k: (INFO_BOXES.append(a[2] if len(a) > 2 else ''), 1)[1])

app = QApplication.instance() or QApplication(sys.argv)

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


def reset_records():
    del ANSWER_QUEUE[:]
    del ASKED[:]
    del INFO_BOXES[:]


def read_json(name):
    """读取当前沙盒里的标注 json"""
    p = os.path.join(Config.ANNOTATION_DIR, name + '.json')
    if not os.path.isfile(p):
        return None
    with open(p, 'r', encoding='utf-8') as f:
        return json.load(f)


def fresh_sandbox(tag):
    """每个用例用独立子沙盒目录，避免 json 互相污染。

    注意：必须同时重建 manager —— 复核窗口内部持有的是
    `Config.ANNOTATION_DIR` 快照，路径变了要重新实例化。
    """
    global SBX
    SBX = os.path.join(SBX_ROOT, tag)
    os.makedirs(SBX, exist_ok=True)
    Config.ANNOTATION_DIR = SBX
    Config.IMAGE_DIR = SBX
    Config.JSON_DIR = SBX


SBX_ROOT = os.path.join(Config.BASE_DIR, '_sbx_%s' % time.strftime('%H%M%S'))
SBX = SBX_ROOT
fresh_sandbox('init')


RESULTS = [
    {'status': 'success', 'image': 'p1.png', 'label': '图像模糊',
     'confidence': 0.90, 'bad_categories': ['图像模糊']},
    {'status': 'success', 'image': 'p2.png', 'label': '不稳定',
     'confidence': 0.80, 'bad_categories': ['不稳定']},
    {'status': 'success', 'image': 'p3.png', 'label': '好图片',
     'confidence': 0.95, 'bad_categories': []},
    {'status': 'success', 'image': 'p4.png', 'label': '不确定',
     'confidence': 0.70, 'bad_categories': []},
]

win = MainWindow()
win.hide()
win.load_current_image = lambda: None
win.image_label.reset_view = lambda: None


def new_review(results=None, index=None):
    dlg = AutoLabelReviewDialog(results if results is not None else RESULTS,
                                win)
    dlg.hide()
    if index:
        dlg.index = index
        dlg.show_current()
    return dlg


# ---------- P1: 按钮存在与外观 ----------
fresh_sandbox('p1')
dlg = new_review()
check('P1a 按钮存在', hasattr(dlg, 'pass_all_btn'))
check('P1b 文本含一键通过',
      '一键通过' in dlg.pass_all_btn.text(), dlg.pass_all_btn.text())
check('P1c toolTip 提到确认', '确认' in dlg.pass_all_btn.toolTip(),
      dlg.pass_all_btn.toolTip())
check('P1d 颜色区别于保存/删除',
      dlg.pass_all_btn.styleSheet() != dlg.save_btn.styleSheet() and
      dlg.pass_all_btn.styleSheet() != dlg.delete_btn.styleSheet())

# ---------- P2: 第一次确认点 No → 不保存 ----------
reset_records()
ANSWER_QUEUE.extend([QMessageBox.No])
dlg.on_pass_all()
check('P2a 只问了 1 次', len(ASKED) == 1, str(len(ASKED)))
check('P2b 没保存任何标注',
      all(read_json('p%d.png' % i) is None for i in range(1, 5)),
      [read_json('p%d.png' % i) for i in range(1, 5)])
check('P2c 计数未变', dlg.saved_count == 0 and dlg.index == 0,
      f'saved={dlg.saved_count} idx={dlg.index}')
check('P2d 提示已取消',
      '已取消一键通过' in dlg.hint_label.text(), dlg.hint_label.text())

# ---------- P3: 第二次确认点 No → 仍不保存 ----------
reset_records()
ANSWER_QUEUE.extend([QMessageBox.Yes, QMessageBox.No])
dlg.on_pass_all()
check('P3a 问了 2 次（二次确认生效）', len(ASKED) == 2, str(len(ASKED)))
check('P3b 二次确认标题为"再次确认"',
      '再次确认' in ASKED[1][0], str(ASKED[1][0]))
check('P3c 依然没保存',
      all(read_json('p%d.png' % i) is None for i in range(1, 5)),
      [read_json('p%d.png' % i) for i in range(1, 5)])
check('P3d 计数未变', dlg.saved_count == 0 and dlg.index == 0)

# ---------- P4 + P5 + P7: 两次 Yes → 全部保存 ----------
reset_records()
fresh_sandbox('p4')
dlg2 = new_review()
# 当前张（p1，模型预测"图像模糊"）改成只勾"噪音过大" → 应按勾选保存
dlg2.tag_buttons['图像模糊'].setChecked(False)
dlg2.tag_buttons['噪音过大'].setChecked(True)
ANSWER_QUEUE.extend([QMessageBox.Yes, QMessageBox.Yes])
dlg2.on_pass_all()
check('P4a 问了 2 次', len(ASKED) == 2, str(len(ASKED)))
check('P4b 计数=4 张', dlg2.saved_count == 4, str(dlg2.saved_count))
check('P4c 索引走到末尾', dlg2.index == len(dlg2.results), str(dlg2.index))
check('P4d 四张 json 都落盘',
      all(read_json('p%d.png' % i) is not None for i in range(1, 5)),
      [read_json('p%d.png' % i) for i in range(1, 5)])
check('P5a 当前张按勾选保存（噪音过大）',
      (read_json('p1.png') or {}).get('label') == '噪音过大',
      str(read_json('p1.png')))
check('P5b 其余按各自预测保存',
      (read_json('p2.png') or {}).get('label') == '不稳定' and
      (read_json('p3.png') or {}).get('label') == '好图片' and
      (read_json('p4.png') or {}).get('label') == '不确定',
      [read_json('p%d.png' % i) for i in (2, 3, 4)])
check('P7a 多问题 bad_categories 完整落盘',
      (read_json('p1.png') or {}).get('bad_categories') == ['噪音过大'],
      str(read_json('p1.png')))
check('P8a 未弹"没有待复核"提示',
      not any('没有待复核' in b for b in INFO_BOXES), str(INFO_BOXES))
check('P9a 汇总含一键通过结果',
      any('一键通过' in b for b in INFO_BOXES), str(INFO_BOXES))

# ---------- P6: 当前张标签被清空 → 跳过该张 ----------
reset_records()
fresh_sandbox('p6')
dlg3 = new_review([RESULTS[0], RESULTS[2]])
dlg3.tag_buttons['图像模糊'].setChecked(False)   # 当前张坏图标签清空
ANSWER_QUEUE.extend([QMessageBox.Yes, QMessageBox.Yes])
dlg3.on_pass_all()
check('P6a 当前张未保存', read_json('p1.png') is None, str(read_json('p1.png')))
check('P6b 其余仍保存',
      (read_json('p3.png') or {}).get('label') == '好图片',
      str(read_json('p3.png')))
check('P6c 计数只算保存成功的', dlg3.saved_count == 1, str(dlg3.saved_count))
check('P6d 汇总提到跳过',
      any('跳过' in b for b in INFO_BOXES), str(INFO_BOXES))

# ---------- P8: 无待复核 ----------
reset_records()
dlg4 = new_review([RESULTS[0]])
dlg4.index = 1        # 越过末尾
dlg4.on_pass_all()
check('P8b 提示没有待复核',
      any('没有待复核' in b for b in INFO_BOXES), str(INFO_BOXES))
check('P8c 未弹确认框', len(ASKED) == 0, str(len(ASKED)))

# ---------- P10: 单张保存失败不中断 ----------
reset_records()
fresh_sandbox('p10')
dlg5 = new_review([RESULTS[0], RESULTS[1], RESULTS[2]])


class FlakyManager(object):
    """对 p2.png 抛错，其余转给真实 manager"""

    def __init__(self, real):
        self.real = real

    def save_annotation(self, image, label, cats=None):
        if image == 'p2.png':
            raise OSError('disk full (simulated)')
        return self.real.save_annotation(image, label, cats)


dlg5.annotation_manager = FlakyManager(dlg5.annotation_manager)
ANSWER_QUEUE.extend([QMessageBox.Yes, QMessageBox.Yes])
dlg5.on_pass_all()
check('P10a 失败不中断：p1/p3 仍保存',
      read_json('p1.png') is not None and read_json('p3.png') is not None,
      [read_json('p1.png'), read_json('p3.png')])
check('P10b 失败张未落盘', read_json('p2.png') is None)
check('P10c 计数=2', dlg5.saved_count == 2, str(dlg5.saved_count))
check('P10d 汇总含失败数',
      any('保存失败' in b for b in INFO_BOXES), str(INFO_BOXES))

print('')
print('==== PASS %d / FAIL %d ====' % (PASS_COUNT[0], FAIL_COUNT[0]))
print('sandbox: %s' % SBX)
sys.exit(1 if FAIL_COUNT[0] else 0)
