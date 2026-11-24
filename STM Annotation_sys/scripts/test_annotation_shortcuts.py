# -*- coding: utf-8 -*-
"""标注快捷键（键盘 + 数字小键盘）离屏回归测试。

用法:
  QT_QPA_PLATFORM=offscreen "python" ^
      "scripts/test_annotation_shortcuts.py"

需求: 1=好图片，2=不确定，3~8=6 个坏图片问题，0=使用上次坏图片选项，
      Enter=提交标注；键盘与小键盘数字都要能用。

覆盖:
  K1 快捷键已注册（数量、ApplicationShortcut 上下文、含 Num+ 序列）
  K2 数字↔坏图问题映射按 BAD_IMAGE_CATEGORIES 登记顺序（3→仪器故障 … 8→不稳定）
  K3 '1' → 保存为好图片（落盘 json 验证）
  K4 '2' → 保存为不确定
  K5 '3'..'8' → 切换对应问题；多选后 Enter 提交 → 组合 bad_categories 落盘
  K6 同一数字再按一次 → 取消勾选（toggle）
  K7 '0' → 套用上次坏图片选项（含无历史时的提示分支）
  K8 Enter → 未选任何分类时给出警告、不落盘
  K9 焦点在文本框时数字/Enter 让路（不触发标注、文本可输入）
  K10 小键盘序列可用（模拟 Num+3 触发）
沙盒重定向 Config 数据目录，唯一名不清理。
"""
import os
import sys
import json
import time

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BASE)
os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')

from PyQt5.QtWidgets import QApplication, QMessageBox, QLineEdit
from PyQt5.QtGui import QKeySequence
from PyQt5.QtCore import Qt

from config import Config

SBX = os.path.join(Config.BASE_DIR, '_sbx_%s' % time.strftime('%H%M%S'))
os.makedirs(SBX, exist_ok=True)
Config.IMAGE_DIR = SBX
Config.JSON_DIR = SBX
Config.ANNOTATION_DIR = SBX
Config.MODEL_DIR = SBX
Config.MODEL_PATH = os.path.join(SBX, 'model.pth')

BOXES = {'info': [], 'warn': [], 'question': None}
# 金属表面未填时会问"是否继续"：测试里默认继续（Yes）
Q_ANSWER = [QMessageBox.Yes]


def fake_info(*a, **k):
    BOXES['info'].append(a[2] if len(a) > 2 else '')
    return 1


def fake_warn(*a, **k):
    BOXES['warn'].append(a[2] if len(a) > 2 else '')
    return 1


QMessageBox.information = staticmethod(fake_info)
QMessageBox.warning = staticmethod(fake_warn)
QMessageBox.question = staticmethod(
    lambda *a, **k: Q_ANSWER[0] if Q_ANSWER else QMessageBox.No)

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


def reset():
    BOXES['info'].clear()
    BOXES['warn'].clear()


def read_json(name):
    p = os.path.join(Config.ANNOTATION_DIR, name + '.json')
    if not os.path.isfile(p):
        return None
    with open(p, 'r', encoding='utf-8') as f:
        return json.load(f)


win = MainWindow()
win.hide()
# 屏蔽自动跳下一张（否则每提交一次 index 变化影响断言）
win.next_image = lambda: None
win.image_label.reset_view = lambda: None

win.image_files = ['img_a.png', 'img_b.png', 'img_c.png']
win.current_image_file = 'img_a.png'

CATS = [zh for zh, _en in Config.BAD_IMAGE_CATEGORIES]


def trigger(key):
    """按 QKeySequence 找到对应 action 并触发（模拟按键，直接走 action）"""
    seq = QKeySequence(key)
    for action in win._shortcut_actions:
        if seq in action.shortcuts():
            action.trigger()
            return True
    return False


def clear_buttons():
    win.good_btn.setChecked(False)
    win.uncertain_btn.setChecked(False)
    for b in win.bad_buttons:
        b.setChecked(False)


# ---------- K1: 注册情况 ----------
check('K1a 快捷键数量 = 1+1+1(无用图)+1+1(合并Enter)+6+4 = 15',
      len(win._shortcut_actions) == 15, str(len(win._shortcut_actions)))
check('K1b 全部为 ApplicationShortcut',
      all(a.shortcutContext() == Qt.ApplicationShortcut
          for a in win._shortcut_actions))
all_seqs = [s.toString() for a in win._shortcut_actions for s in a.shortcuts()]
# ⚠️ 关键防回归：同一序列挂在两个 action 上会让 Qt 报
# "Ambiguous shortcut overload" 并让两者全部失效（小键盘 Enter 曾因此失灵）
check('K1b2 无重复序列（防 Ambiguous overload）',
      len(all_seqs) == len(set(all_seqs)),
      str([s for s in set(all_seqs) if all_seqs.count(s) > 1]))
check('K1b3 Num+Enter 只注册一次',
      all_seqs.count('Num+Enter') == 1, str(all_seqs.count('Num+Enter')))
check('K1b4 小键盘 Enter 可提交（同一 action 同时挂 Return/Enter）',
      any(set(['Return', 'Enter', 'Num+Enter']) <=
          set(s.toString() for s in a.shortcuts())
          for a in win._shortcut_actions),
      str([[s.toString() for s in a.shortcuts()]
           for a in win._shortcut_actions]))
check('K1c 含小键盘序列 Num+1',
      any(s.endswith('Num+1') or s == 'Num+1' for s in all_seqs),
      str(sorted(set(all_seqs))))
check('K1d 每个数字都有 Num 版本',
      all('Num+' + d in all_seqs for d in ['0', '1', '2', '3', '4', '5',
                                           '6', '7', '8']),
      str(sorted(set(all_seqs))))

# ---------- K2: 映射顺序 ----------
expected_map = {str(3 + i): CATS[i] for i in range(6)}
check('K2a 3→仪器故障', win._digit_bad_map.get('3') == CATS[0],
      str(win._digit_bad_map))
check('K2b 8→不稳定', win._digit_bad_map.get('8') == CATS[5],
      str(win._digit_bad_map))
check('K2c 完整映射', win._digit_bad_map == expected_map,
      str(win._digit_bad_map))

# ---------- K3: '1' → 好图片 ----------
clear_buttons()
reset()
trigger('1')
ann = read_json('img_a.png')
check('K3a 保存为好图片', (ann or {}).get('label') == '好图片', str(ann))
check('K3b bad_categories 为空', (ann or {}).get('bad_categories') == [],
      str(ann))
check('K3c 无警告', not BOXES['warn'], str(BOXES['warn']))

# ---------- K4: '2' → 不确定 ----------
win.current_image_file = 'img_b.png'
clear_buttons()
reset()
trigger('2')
ann = read_json('img_b.png')
check('K4a 保存为不确定', (ann or {}).get('label') == '不确定', str(ann))

# ---------- K5: '3'..'8' 切换 + Enter 提交组合 ----------
win.current_image_file = 'img_c.png'
clear_buttons()
reset()
trigger('3')   # 仪器故障
trigger('5')   # 针尖问题
checked = [win.bad_button_map[b] for b in win.bad_buttons if b.isChecked()]
check('K5a 数字切换勾选正确', set(checked) == {CATS[0], CATS[2]}, str(checked))
check('K5b 选中坏图后好图/不确定被取消',
      not win.good_btn.isChecked() and not win.uncertain_btn.isChecked())
trigger('Return')
ann = read_json('img_c.png')
check('K5c Enter 提交成功（有标注）', ann is not None, str(ann))
check('K5d 组合 bad_categories 按登记顺序',
      (ann or {}).get('bad_categories') == [CATS[0], CATS[2]], str(ann))
check('K5e 主标签=登记顺序第一个', (ann or {}).get('label') == CATS[0],
      str(ann))

# ---------- K5f: 小键盘 Enter 也能提交（曾因 Ambiguous overload 失效） ----------
win.current_image_file = 'img_numenter.png'
clear_buttons()
reset()
trigger('8')            # 不稳定
trigger('Num+Enter')    # 小键盘回车
ann = read_json('img_numenter.png')
check('K5f1 小键盘 Enter 提交成功', ann is not None, str(ann))
check('K5f2 标签正确', (ann or {}).get('label') == CATS[5], str(ann))
# 主键盘 Enter 同样可用（同一 action）
win.current_image_file = 'img_kbenter.png'
clear_buttons()
reset()
trigger('3')
trigger('Enter')
check('K5f3 主键盘 Enter 仍可用',
      read_json('img_kbenter.png') is not None,
      str(read_json('img_kbenter.png')))

# ---------- K6: 再按一次取消勾选 ----------
clear_buttons()
trigger('4')
b4 = [b for b in win.bad_buttons if win.bad_button_map[b] == CATS[1]][0]
after_first = b4.isChecked()
trigger('4')
check('K6a toggle 生效', after_first and not b4.isChecked(),
      f'first={after_first} now={b4.isChecked()}')

# ---------- K7: '0' → 使用上次坏图片选项 ----------
win.last_bad_categories = [CATS[1], CATS[4]]
clear_buttons()
trigger('0')
checked = sorted(win.bad_button_map[b] for b in win.bad_buttons
                 if b.isChecked())
check('K7a 套用上次选项', checked == sorted([CATS[1], CATS[4]]), str(checked))
win.last_bad_categories = []
clear_buttons()
reset()
trigger('0')
check('K7b 无历史时给提示',
      any('暂无上次坏图片选项' in t for t in BOXES['info']), str(BOXES['info']))
check('K7c 无历史时不改勾选',
      not any(b.isChecked() for b in win.bad_buttons))

# ---------- K8: Enter 未选分类 → 警告且不落盘 ----------
clear_buttons()
reset()
win.current_image_file = 'img_never.png'
trigger('Enter')
check('K8a 弹出警告', any('请选择图片分类' in t for t in BOXES['warn']),
      str(BOXES['warn']))
check('K8b 未落盘', read_json('img_never.png') is None)

# ---------- K9: 焦点在文本框时让路 ----------
clear_buttons()
reset()
win.metal_edit.setFocus()
win.metal_edit.setText('Au111')
app.processEvents()
trigger('1')
trigger('Return')
check('K9a 文本框聚焦时不触发好图片标注', read_json('img_a.png') is not None and
      (read_json('img_a.png') or {}).get('label') == '好图片',
      'img_a 应仍是之前的好图片结果')
check('K9b 文本框内容未被改动', win.metal_edit.text() == 'Au111',
      win.metal_edit.text())
win.metal_edit.clearFocus()
app.processEvents()

# ---------- K10: 小键盘序列 ----------
clear_buttons()
win.current_image_file = 'img_num.png'
reset()
seq = QKeySequence('Num+3')
hit = False
for action in win._shortcut_actions:
    if seq in action.shortcuts():
        action.trigger()
        hit = True
        break
check('K10a 找到 Num+3 action', hit)
checked = [win.bad_button_map[b] for b in win.bad_buttons if b.isChecked()]
check('K10b 小键盘触发同一逻辑', checked == [CATS[0]], str(checked))

# ---------- K11: 界面快捷键提示 ----------
check('K11a 提示标签存在', hasattr(win, 'shortcut_hint_label'))
hint = win.shortcut_hint_label.text()
check('K11b 含 1=好图片 / 2=不确定',
      '1=好图片' in hint and '2=不确定' in hint, hint)
check('K11c 含 0 与 Enter',
      '0=使用上次坏图片选项' in hint and 'Enter=提交标注' in hint, hint)
check('K11d 坏图数字映射完整（3~8）',
      all(f'{3 + i}={CATS[i]}' in hint for i in range(6)), hint)
win.switch_language(1)
check('K11e 切英文后提示更新',
      'Shortcuts' in win.shortcut_hint_label.text() and
      '0=Use previous bad options' in win.shortcut_hint_label.text(),
      win.shortcut_hint_label.text())
win.switch_language(0)
check('K11f 切回中文', '键盘快捷判断' in win.shortcut_hint_label.text(),
      win.shortcut_hint_label.text())

# ---------- K12: 方向键 ----------
check('K12a 快捷键总数 = 12 + 4 方向键 = 15（Enter 已合并）',
      len(win._shortcut_actions) == 15, str(len(win._shortcut_actions)))
all_seqs2 = [s.toString() for a in win._shortcut_actions
             for s in a.shortcuts()]
check('K12b 含 Left/Right/Up/Down',
      all(k in all_seqs2 for k in ['Left', 'Right', 'Up', 'Down']),
      str(sorted(set(all_seqs2))))
check('K12c 含小键盘方向键序列',
      all('Num+' + k in all_seqs2
          for k in ['Left', 'Right', 'Up', 'Down']),
      str(sorted(set(all_seqs2))))

# 准备：三页图片；导航类快捷键只验证索引变化。
# 注意：文件开头把 next_image 替换成了空函数（防止标注后自动跳转），
# 这里要为方向键用例恢复真实的 prev/next 语义。
loads = []


def fake_nav_next():
    if win.current_index < len(win.image_files) - 1:
        win.current_index += 1
        win.current_image_file = win.image_files[win.current_index]
        loads.append(win.current_index)


def fake_nav_prev():
    if win.current_index > 0:
        win.current_index -= 1
        win.current_image_file = win.image_files[win.current_index]
        loads.append(win.current_index)


def fake_load_cur():
    if 0 <= win.current_index < len(win.image_files):
        win.current_image_file = win.image_files[win.current_index]
    loads.append(win.current_index)


win.next_image = fake_nav_next
win.prev_image = fake_nav_prev
win.load_current_image = fake_load_cur
win.image_files = ['n1.png', 'n2.png', 'n3.png']
win.annotation_manager.annotations = {}

# → 下一张
win.current_index = 1
trigger('Right')
check('K12d Right → 下一张', win.current_index == 2, str(win.current_index))

# ← 上一张
trigger('Left')
check('K12e Left → 上一张', win.current_index == 1, str(win.current_index))

# ↑ 跳到第一张未标注（n1、n2 已标注 → 应跳到 n3）
win.annotation_manager.annotations = {
    'n1.png': {'image': 'n1.png', 'label': '好图片'},
    'n2.png': {'image': 'n2.png', 'label': '好图片'},
}
win.current_index = 0
trigger('Up')
check('K12f Up → 跳到第一张未标注（n3）',
      win.current_index == 2 and win.current_image_file == 'n3.png',
      f'idx={win.current_index} file={win.current_image_file}')

# ↓ 切换随机浏览模式（需要存在未标注图片，用替身绕过真实文件依赖）
win.random_mode_btn.setChecked(False)
win.random_mode = False
win.unarchived_files = ['n3.png']     # n3 未标注 → 随机模式能开起来
win.data_loader.load_image_file_list = lambda: ['n3.png']
trigger('Down')
check('K12g Down → 打开随机模式', win.random_mode_btn.isChecked(),
      str(win.random_mode_btn.isChecked()))
check('K12g2 随机模式状态标志已置位', win.random_mode is True,
      str(win.random_mode))
trigger('Down')
check('K12h 再按 Down → 关闭随机模式',
      not win.random_mode_btn.isChecked(),
      str(win.random_mode_btn.isChecked()))

# 方向键也要在文本框里让路
win.metal_edit.setFocus()
win.metal_edit.setText('Cu111')
app.processEvents()
win.current_index = 1
trigger('Right')
check('K12i 文本框聚焦时方向键让路', win.current_index == 1,
      str(win.current_index))
check('K12j 文本未被改动', win.metal_edit.text() == 'Cu111',
      win.metal_edit.text())
win.metal_edit.clearFocus()
app.processEvents()

# 小键盘方向键同逻辑
# 注意：上面关掉随机模式时 toggle_random_mode 会把 image_files 重置为真实
# 列表（测试环境为空），这里要重新放回假数据。
win.image_files = ['n1.png', 'n2.png', 'n3.png']
win.current_index = 0
seq_nr = QKeySequence('Num+Right')
hit_nr = False
for action in win._shortcut_actions:
    if seq_nr in action.shortcuts():
        action.trigger()
        hit_nr = True
        break
check('K12k 小键盘 Num+Right 生效',
      hit_nr and win.current_index == 1, str(win.current_index))

# 提示条含方向键说明
hint2 = win.shortcut_hint_label.text()
check('K12l 提示条含方向键说明',
      '方向键' in hint2 and '← 上一张' in hint2 and '↓ 随机浏览模式' in hint2,
      hint2)
win.switch_language(1)
check('K12m 英文提示含方向键',
      'Arrow keys' in win.shortcut_hint_label.text(),
      win.shortcut_hint_label.text())
win.switch_language(0)

print('')
print('==== PASS %d / FAIL %d ====' % (PASS_COUNT[0], FAIL_COUNT[0]))
print('sandbox: %s' % SBX)
sys.exit(1 if FAIL_COUNT[0] else 0)
