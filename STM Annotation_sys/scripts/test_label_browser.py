# -*- coding: utf-8 -*-
"""按标签浏览对话框（views/widgets/label_browser_dialog.py）回归测试。

用法:
  QT_QPA_PLATFORM=offscreen "python" ^
      scripts/test_label_browser.py

覆盖:
  L1  标签清单收集：各原因的包含计数、组合原因合并
  L2  包含模式：勾"图像模糊"命中所有含模糊的图（含组合）
  L3  精确组合模式：勾模糊+噪音 只命中恰好两项组合；包含模式命中并集
  L4  主标签浏览：好图片/无用图像/未注明原因/不确定/未分类
  L5  主标签与坏图原因混勾（OR 关系）
  L6  空选择 → 结果为空
  L7  跳转回传 selected_image；结果按文件名排序
  L8  结果项显示 [原因组合] 后缀
"""
import os
import sys
import types

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BASE)
os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')

from PyQt5.QtCore import Qt
from PyQt5.QtWidgets import QApplication

PASS = []
FAIL = []


def check(name, condition, detail=''):
    if condition:
        PASS.append(name)
        print(f'  PASS  {name}')
    else:
        FAIL.append(f'{name} {detail}')
        print(f'  FAIL  {name}  {detail}')


app = QApplication.instance() or QApplication(sys.argv)

from views.widgets.label_browser_dialog import LabelBrowserDialog

ANN = {
    'a_好.png':    {'label': '好图片'},
    'b_模糊.png':  {'label': '坏图片', 'bad_categories': ['图像模糊']},
    'c_噪音.png':  {'label': '坏图片', 'bad_categories': ['噪音过大']},
    'd_模噪.png':  {'label': '坏图片', 'bad_categories': ['噪音过大', '图像模糊']},
    'e_稳糊.png':  {'label': '坏图片', 'bad_categories': ['不稳定', '图像模糊']},
    # 旧式数据：主标签直接是原因，无 bad_categories
    'f_旧模糊.png': {'label': '图像模糊'},
    'g_无原因.png': {'label': '坏图片'},
    'h_无用.png':  {'label': '无用图像'},
    'i_不确定.png': {'label': '不确定'},
    'j_未分类.png': {'label': ''},
}
fake_am = types.SimpleNamespace(annotations=ANN)

dlg = LabelBrowserDialog(fake_am)


def set_check(key, on=True):
    for i in range(dlg.label_list.count()):
        item = dlg.label_list.item(i)
        if item.data(Qt.UserRole) == key:
            item.setCheckState(Qt.Checked if on else Qt.Unchecked)
            return True
    return False


def names():
    return [dlg.result_list.item(i).data(Qt.UserRole)
            for i in range(dlg.result_list.count())]


# ======================================================================
print('\n[L1] 标签清单收集')
check('L1a 图像模糊包含计数=4（b/d/e/f，含组合）',
      dlg.reason_counts.get('图像模糊') == 4, str(dlg.reason_counts))
check('L1b 噪音过大包含计数=2（c/d）',
      dlg.reason_counts.get('噪音过大') == 2, str(dlg.reason_counts))
check('L1c 不稳定包含计数=1（e）',
      dlg.reason_counts.get('不稳定') == 1, str(dlg.reason_counts))
check('L1d 好图片 kind 计数=1', dlg._kind_counts.get('good') == 1)
check('L1e 未分类 kind 计数=1', dlg._kind_counts.get('uncategorized') == 1)

# ======================================================================
print('\n[L2] 包含模式（默认）')
check('L2a 默认是包含模式', dlg.include_mode_btn.isChecked())
check('L2b 空选择结果为空', names() == [])
set_check('reason:图像模糊')
check('L2c 勾模糊 → 命中 b/d/e/f 共 4 张',
      names() == ['b_模糊.png', 'd_模噪.png', 'e_稳糊.png', 'f_旧模糊.png'],
      str(names()))

# ======================================================================
print('\n[L3] 精确组合模式 vs 包含模式')
set_check('reason:噪音过大')
# 包含模式：模糊 OR 噪音 → b/c/d/e/f
check('L3a 包含模式勾两项 → 并集 5 张',
      len(names()) == 5, str(names()))
dlg.exact_mode_btn.setChecked(True)
# 精确模式：原因集合 = {模糊, 噪音} → 只 d
check('L3b 精确模式勾两项 → 只命中 d（模糊+噪音组合）',
      names() == ['d_模噪.png'], str(names()))
set_check('reason:噪音过大', on=False)
set_check('reason:不稳定', on=False)
check('L3c 精确模式勾单模糊 → 只 b/f（恰好只有模糊）',
      names() == ['b_模糊.png', 'f_旧模糊.png'], str(names()))
# 注意：互斥组内无其他选中项时 setChecked(False) 不生效（Qt 特性），
# 必须勾回 include 按钮才能切回包含模式
dlg.include_mode_btn.setChecked(True)
check('L3d 已切回包含模式', dlg.include_mode_btn.isChecked()
      and not dlg.exact_mode_btn.isChecked())

# ======================================================================
print('\n[L4] 主标签浏览')
set_check('reason:图像模糊', on=False)
set_check('kind:good')
check('L4a 勾好图片 → a', names() == ['a_好.png'], str(names()))
set_check('kind:good', on=False)
set_check('kind:useless')
check('L4b 勾无用图像 → h', names() == ['h_无用.png'], str(names()))
set_check('kind:useless', on=False)
set_check('kind:uncertain')
check('L4c 勾不确定 → i', names() == ['i_不确定.png'], str(names()))
set_check('kind:uncertain', on=False)
set_check('kind:uncategorized')
check('L4d 勾未分类 → j', names() == ['j_未分类.png'], str(names()))
set_check('kind:uncategorized', on=False)
set_check('kind:bad_noreason')
check('L4e 勾坏图片（未注明原因）→ g', names() == ['g_无原因.png'],
      str(names()))
set_check('kind:bad_noreason', on=False)

# ======================================================================
print('\n[L5] 主标签与原因混勾（OR 关系）')
set_check('reason:图像模糊')
set_check('kind:good')
check('L5a 勾好图片+模糊 → a/b/d/e/f 共 5 张', len(names()) == 5,
      str(names()))
set_check('kind:good', on=False)
set_check('reason:图像模糊', on=False)

# ======================================================================
print('\n[L6] 结果项显示标签后缀')
set_check('reason:噪音过大')
first_item = dlg.result_list.item(0)
check('L6a 列表项带 [原因] 后缀',
      '[噪音过大' in first_item.text() or '+噪音过大]' in first_item.text(),
      first_item.text())
set_check('reason:噪音过大', on=False)

# ======================================================================
print('\n[L7] 跳转回传')
set_check('kind:useless')
dlg.result_list.setCurrentRow(0)
dlg._jump()
check('L7a selected_image 回传', dlg.selected_image == 'h_无用.png',
      str(dlg.selected_image))
check('L7b results 为全部命中并按文件名排序', dlg.results == ['h_无用.png'])
check('L7c 对话框以 Accepted 关闭', dlg.result() == 1)

# ======================================================================
print('\n' + '=' * 60)
print(f'PASS {len(PASS)} / {len(PASS) + len(FAIL)}')
if FAIL:
    print('FAILED:')
    for item in FAIL:
        print('  -', item)
    sys.exit(1)
print('ALL GREEN')
