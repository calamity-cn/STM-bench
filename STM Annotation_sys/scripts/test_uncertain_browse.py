# -*- coding: utf-8 -*-
"""「按序浏览所有不确定图片」离屏回归测试。

用法:
  QT_QPA_PLATFORM=offscreen "python" ^
      "scripts/test_uncertain_browse.py"

覆盖:
  U1  按钮存在 / 文本 / 工具提示 / 可勾选
  U2  进入模式：浏览列表 = 不确定子集（保持原顺序）、index 0、按钮变"退出"
  U3  没有不确定图片 → 提示弹窗、不进入模式、按钮复位
  U4  改判好图片 → 移出队列、停下一张不确定、状态栏报剩余数
  U5  仍标不确定 → 保留在队列、走普通下一张
  U6  浏览到末尾 → 停留并提示"已到最后一张不确定图片"
  U7  队列清空 → 自动退出 + 恢复完整列表 + 汇总弹窗
  U8  手动再点按钮 → 退出模式、恢复完整列表
  U9  与随机模式互斥（不确定 → 随机 / 随机 → 不确定 双向）
  U10 走真实 submit_annotation 流程验证 _annotate_image 的 advance 钩子
  U11 语言切换后按钮文本中英正确（未激活 / 激活两种状态）
  U12 索引显示带 ❓ 标记（真实 load_current_image 分支）
沙盒重定向 Config 数据目录；iter_image_files / load_current_image 用轻量替身。
"""
import os
import sys
import time
import types

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BASE)
os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')

from PyQt5.QtWidgets import QApplication, QMessageBox
from PyQt5.QtCore import QTimer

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
QMessageBox.question = staticmethod(lambda *a, **k: QMessageBox.Yes)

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

# 替身：加载只更新 current_image_file，不解码图片
loads = []


def fake_load():
    if 0 <= win.current_index < len(win.image_files):
        win.current_image_file = win.image_files[win.current_index]
    loads.append(win.current_index)


win.load_current_image = fake_load
win.image_label.reset_view = lambda: None

# 完整浏览列表替身（12 张，模拟 iter_image_files 递归含已归档）
FAKE = ['u_%02d.png' % i for i in range(1, 13)]
win.data_loader.iter_image_files = lambda: [(n, SBX + '/' + n) for n in FAKE]


def set_anns(uncertain_idx, good_idx=()):
    """构造标注：uncertain_idx 标「不确定」，good_idx 标「好图片」，其余无记录"""
    anns = {}
    for i in uncertain_idx:
        anns[FAKE[i]] = {'image': FAKE[i], 'label': '不确定',
                         'bad_categories': []}
    for i in good_idx:
        anns[FAKE[i]] = {'image': FAKE[i], 'label': '好图片',
                         'bad_categories': []}
    win.annotation_manager.annotations = anns


def reset_mode_state():
    """强制回到未激活状态（清模式 + 恢复完整列表）"""
    win.uncertain_mode = False
    win.uncertain_list = []
    win.random_mode = False
    win.uncertain_review_btn.setChecked(False)
    win._update_uncertain_btn_text()
    win.image_files = list(FAKE)
    win.current_index = 0
    loads.clear()
    QBOX['last'] = None


# ---------- U1: 按钮存在 ----------
check('U1a 按钮存在', hasattr(win, 'uncertain_review_btn'))
check('U1b 按钮文本', '按序浏览所有不确定图片' in win.uncertain_review_btn.text(),
      win.uncertain_review_btn.text())
check('U1c 工具提示非空', bool(win.uncertain_review_btn.toolTip()))
check('U1d 可勾选', win.uncertain_review_btn.isCheckable())

# ---------- U2: 进入模式 ----------
set_anns(uncertain_idx=[1, 4, 8])
reset_mode_state()
win.uncertain_review_btn.click()   # 用户点击 → 进入
check('U2a 模式开启', win.uncertain_mode is True)
check('U2b 列表=不确定子集且保持原顺序',
      win.image_files == [FAKE[1], FAKE[4], FAKE[8]],
      str(win.image_files))
check('U2c 从第 1 张开始', win.current_index == 0
      and win.current_image_file == FAKE[1],
      '%s %s' % (win.current_index, win.current_image_file))
check('U2d 按钮变退出并带剩余数',
      '退出不确定浏览' in win.uncertain_review_btn.text()
      and '（3）' in win.uncertain_review_btn.text(),
      win.uncertain_review_btn.text())
check('U2e 状态栏提示 3 张',
      '3 张' in win.statusBar().currentMessage(),
      win.statusBar().currentMessage())

# ---------- U4: 改判好图片 → 移出队列 ----------
reset_mode_state()
set_anns(uncertain_idx=[1, 4, 8])
win.uncertain_review_btn.click()
loads.clear()
win._advance_uncertain_review(FAKE[1], '好图片')
check('U4a 移出队列剩 2 张', win.image_files == [FAKE[4], FAKE[8]],
      str(win.image_files))
check('U4b 停在下一张不确定', win.current_index == 0
      and win.current_image_file == FAKE[4],
      '%s %s' % (win.current_index, win.current_image_file))
check('U4c 模式仍开启', win.uncertain_mode is True)
check('U4d 按钮剩余数刷新为 2', '（2）' in win.uncertain_review_btn.text(),
      win.uncertain_review_btn.text())
check('U4e 状态栏报剩余 2',
      '2 张不确定' in win.statusBar().currentMessage(),
      win.statusBar().currentMessage())

# ---------- U5: 仍标不确定 → 保留 + 普通下一张 ----------
reset_mode_state()
set_anns(uncertain_idx=[1, 4, 8])
win.uncertain_review_btn.click()
win._advance_uncertain_review(FAKE[1], '好图片')   # 列表 = [u_02->05, u_09]
win._advance_uncertain_review(FAKE[4], '不确定')   # 保留，走 next
check('U5a 仍标不确定不移出', win.image_files == [FAKE[4], FAKE[8]],
      str(win.image_files))
check('U5b 走普通下一张', win.current_index == 1
      and win.current_image_file == FAKE[8],
      '%s %s' % (win.current_index, win.current_image_file))

# ---------- U6: 浏览到末尾 → 停留提示 ----------
reset_mode_state()
set_anns(uncertain_idx=[3])
win.uncertain_review_btn.click()   # 列表 = [u_04]
win.next_image()
check('U6a 停在最后一张', win.current_index == 0
      and win.uncertain_mode is True,
      '%s %s' % (win.current_index, win.uncertain_mode))
check('U6b 提示已到最后一张',
      '已到最后一张不确定图片' in win.statusBar().currentMessage(),
      win.statusBar().currentMessage())

# ---------- U7: 队列清空 → 自动退出 + 汇总 ----------
reset_mode_state()
set_anns(uncertain_idx=[3, 7])
win.uncertain_review_btn.click()   # [u_04, u_08]
win._advance_uncertain_review(FAKE[3], '图像模糊')
QBOX['last'] = None
win._advance_uncertain_review(FAKE[7], '好图片')
check('U7a 队列空后自动退出', win.uncertain_mode is False
      and win.uncertain_list == [])
check('U7b 恢复完整 12 张列表', win.image_files == FAKE,
      str(len(win.image_files)))
check('U7c 按钮复位为未激活文本',
      '按序浏览所有不确定图片' in win.uncertain_review_btn.text()
      and not win.uncertain_review_btn.isChecked(),
      win.uncertain_review_btn.text())
check('U7d 汇总弹窗提示完毕',
      '全部不确定图片已重新批注完毕' in QBOX['last'],
      QBOX['last'])
check('U7e 状态栏带完成标记',
      win.statusBar().currentMessage().startswith('🎉'),
      win.statusBar().currentMessage())

# ---------- U3: 没有不确定 → 提示且不进入 ----------
reset_mode_state()
set_anns(uncertain_idx=[], good_idx=range(12))
QBOX['last'] = None
win.uncertain_review_btn.click()
check('U3a 提示没有不确定图片', '没有标注为不确定的图片' in QBOX['last'],
      QBOX['last'])
check('U3b 模式未开启', win.uncertain_mode is False)
check('U3c 按钮回到未选中', win.uncertain_review_btn.isChecked() is False)

# ---------- U8: 手动再点退出 ----------
set_anns(uncertain_idx=[2, 5])
reset_mode_state()
win.uncertain_review_btn.click()   # 进入
win.uncertain_review_btn.click()   # 再点 → 退出
check('U8a 退出后模式关闭', win.uncertain_mode is False)
check('U8b 恢复完整列表', win.image_files == FAKE, str(len(win.image_files)))
check('U8c 回到 index 0', win.current_index == 0)
check('U8d 按钮复位', not win.uncertain_review_btn.isChecked()
      and '按序浏览所有不确定图片' in win.uncertain_review_btn.text(),
      win.uncertain_review_btn.text())
check('U8e 状态栏退出提示',
      '已退出不确定浏览' in win.statusBar().currentMessage(),
      win.statusBar().currentMessage())

# ---------- U9: 与随机模式互斥 ----------
# U9a 不确定 → 随机
set_anns(uncertain_idx=[1, 4])
reset_mode_state()
win.uncertain_review_btn.click()
win.unarchived_files = [FAKE[0], FAKE[2]]   # 未标注（anns 里只有 1/4）
win.random_mode_btn.setChecked(True)
check('U9a1 进随机后不确定模式退出', win.uncertain_mode is False
      and not win.uncertain_review_btn.isChecked())
check('U9a2 随机模式开启', win.random_mode is True)
check('U9a3 随机列表来自未标注',
      sorted(win.image_files) == [FAKE[0], FAKE[2]],
      str(win.image_files))
# U9b 随机 → 不确定
QBOX['last'] = None
win.uncertain_review_btn.click()
check('U9b1 进不确定后随机退出', win.random_mode is False)
check('U9b2 不确定模式开启', win.uncertain_mode is True)
check('U9b3 列表为不确定子集', win.image_files == [FAKE[1], FAKE[4]],
      str(win.image_files))
win.uncertain_review_btn.click()   # 退出，避免影响后续

# ---------- U10: 真实标注流程走 advance 钩子 ----------
# good_btn 是"点击直接标注"按钮（非勾选），点击等价于 _annotate_image('好图片')
set_anns(uncertain_idx=[1, 4, 8])
reset_mode_state()
win.uncertain_review_btn.click()
QTimer.singleShot = staticmethod(lambda ms, fn: fn())   # 立即执行定时跳转
win.metal_edit.setText('Au')
QBOX['last'] = None
win._annotate_image('好图片')
check('U10a 标注后移出队列', win.image_files == [FAKE[4], FAKE[8]],
      str(win.image_files))
check('U10b 标注确实落盘为好图片',
      win.annotation_manager.annotations.get(FAKE[1], {}).get('label')
      == '好图片',
      str(win.annotation_manager.annotations.get(FAKE[1])))
check('U10c 当前张为下一张不确定', win.current_image_file == FAKE[4],
      str(win.current_image_file))
check('U10d 预测标签已刷新', '已标注' in win.prediction_label.text(),
      win.prediction_label.text())

# ---------- U11: 语言切换 ----------
reset_mode_state()
win.switch_language(1)   # en
check('U11a 英文未激活文本',
      win.uncertain_review_btn.text() == '❓ Browse All Uncertain Images',
      win.uncertain_review_btn.text())
set_anns(uncertain_idx=[1, 4])
win.uncertain_review_btn.click()
check('U11b 英文激活文本',
      'Exit Uncertain Review' in win.uncertain_review_btn.text()
      and '（2）' in win.uncertain_review_btn.text(),
      win.uncertain_review_btn.text())
win.switch_language(0)   # zh
check('U11c 切回中文激活文本',
      '退出不确定浏览' in win.uncertain_review_btn.text(),
      win.uncertain_review_btn.text())
win.uncertain_review_btn.click()

# ---------- U12: 索引显示 ❓（真实 load_current_image 分支） ----------
set_anns(uncertain_idx=[1, 4, 8])
reset_mode_state()
win.uncertain_review_btn.click()
# 临时换回真实 load_current_image（图片缺失走异常兜底分支，不会崩）
win.load_current_image = types.MethodType(MainWindow.load_current_image, win)
try:
    win.load_current_image()
finally:
    win.load_current_image = fake_load
check('U12a 索引显示 1/3 ❓',
      win.index_label.text() == '1/3 ❓',
      win.index_label.text())
win.uncertain_review_btn.click()   # 退出（fake_load 不刷新 index_label，需真刷一次）
win.load_current_image = types.MethodType(MainWindow.load_current_image, win)
try:
    win.load_current_image()
finally:
    win.load_current_image = fake_load
check('U12b 退出后索引无标记',
      win.index_label.text() == '1/12',
      win.index_label.text())

# ---------- 汇总 ----------
print()
print('==== PASS %d / FAIL %d ====' % (PASS_COUNT[0], FAIL_COUNT[0]))
print('sandbox: %s' % SBX)
sys.exit(0 if FAIL_COUNT[0] == 0 else 1)
