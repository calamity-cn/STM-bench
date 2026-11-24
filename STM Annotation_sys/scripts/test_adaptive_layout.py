# -*- coding: utf-8 -*-
"""侧栏面板「窗口自适应」离屏回归测试。

背景（2026-10-08 用户报障）：
  QWindowsWindow::setGeometry: Unable to set geometry 1920x1073... on DISPLAY5
  + 截图显示「坏图片 - 具体问题」按钮文字互相重叠。

根因：中间/右侧面板把 20+ 个控件垂直硬堆，布局最小高度 1073px 超过
  1080p 屏可用高度（减任务栏/标题栏 ~1009px）→ Qt 强行压缩控件重叠。

修复：两个侧栏面板的内容各包进 QScrollArea（widgetResizable=True）——
  窗口够高时与普通布局无异；不够高时出滚动条，控件保持最小尺寸。

用法:
  QT_QPA_PLATFORM=offscreen "python" ^
      "scripts/test_adaptive_layout.py"

覆盖:
  A1  窗口最小高度足够低（≤ 780，能放进 1080p@125% 缩放的可用区）
  A2  中/右面板各包一个 QScrollArea（widgetResizable、无框、纵向按需、横向关）
  A3  小窗口(800x600) show 后：6 个坏图按钮各保持 34px、bad_group ≥ 250、
      右侧滚动条可滚（range > 0）—— 不再压扁/重叠
  A4  恢复默认尺寸后按钮仍 34px
  A5  全部控件引用完好（面板重构不影响 win.xxx 访问）
  A6  中/右面板宽度约束保持（min 430/300，max 560/400）
  A7  视口透明用 ::viewport 选择器（防级联把无背景色按钮渲染成黑块）
  A8  窗口最终 minimumHeight ≤ 780（布局 min 覆盖显式 500，旧值 1073）
  A9  上一张/下一张按钮像素亮度 > 150（回归：无选择器 QSS 级联曾把它们变黑块）
"""
import os
import sys
import time

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BASE)
os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')

from PyQt5.QtWidgets import QApplication, QScrollArea
from PyQt5.QtCore import Qt

from config import Config

SBX = os.path.join(Config.BASE_DIR, '_sbx_%s' % time.strftime('%H%M%S'))
os.makedirs(SBX, exist_ok=True)
Config.IMAGE_DIR = SBX
Config.JSON_DIR = SBX
Config.ANNOTATION_DIR = SBX
Config.MODEL_DIR = SBX
Config.MODEL_PATH = os.path.join(SBX, 'model.pth')

app = QApplication.instance() or QApplication(sys.argv)

from views.main_window import MainWindow

PASS_COUNT = [0]
FAIL_COUNT = [0]
FAILED_NAMES = []


def check(name, cond, detail=''):
    if cond:
        PASS_COUNT[0] += 1
        print('[PASS] %s' % name)
    else:
        FAIL_COUNT[0] += 1
        FAILED_NAMES.append(name)
        print('[FAIL] %s  %s' % (name, detail))


win = MainWindow()
win.hide()

# ---------- A1 窗口最小尺寸 ----------
msh = win.minimumSizeHint()
check('A1a 窗口最小高度 ≤ 780（旧布局为 1073，超过 1080p 可用高度）',
      msh.height() <= 780, str(msh.height()))
check('A1b 窗口最小宽度 ≤ 1300', msh.width() <= 1300, str(msh.width()))

# ---------- A5 控件引用完好（重构不影响外部访问） ----------
for attr in ('good_btn', 'useless_btn', 'uncertain_btn', 'bad_group',
             'bad_buttons', 'copy_bad_categories_btn', 'submit_btn',
             'shortcut_hint_label', 'prediction_label', 'stats_label',
             'organize_btn', 'train_btn', 'load_btn', 'image_label',
             'feature_text', 'info_text', 'prev_btn', 'next_btn'):
    check('A5 %s 存在' % attr, hasattr(win, attr))

# ---------- A6 面板宽度约束 ----------
mid = win.feature_text.parent().parent()   # content -> scroll -> panel
# 更稳的方式：沿 parent 链找 QScrollArea
def _own_scroll(widget):
    p = widget.parent()
    while p is not None:
        if isinstance(p, QScrollArea):
            return p
        p = p.parent()
    return None


mid_scroll = _own_scroll(win.feature_text)
right_scroll = _own_scroll(win.bad_group)
check('A2a 中面板有 QScrollArea', mid_scroll is not None)
check('A2b 右面板有 QScrollArea', right_scroll is not None)
if mid_scroll and right_scroll:
    for name, s in (('中', mid_scroll), ('右', right_scroll)):
        check('A2 %s滚动 widgetResizable' % name, s.widgetResizable())
        check('A2 %s滚动无框' % name,
              s.frameShape() == QScrollArea.NoFrame)
        check('A2 %s纵向按需' % name,
              s.verticalScrollBarPolicy() == Qt.ScrollBarAsNeeded)
        check('A2 %s横向关闭（minWidth 已保证宽度）' % name,
              s.horizontalScrollBarPolicy() == Qt.ScrollBarAlwaysOff)
    check('A6a 中面板 min 宽 300',
          mid_scroll.parent().minimumWidth() == 300,
          str(mid_scroll.parent().minimumWidth()))
    check('A6b 中面板 max 宽 520',
          mid_scroll.parent().maximumWidth() == 520)
    check('A6c 右面板 min 宽 270',
          right_scroll.parent().minimumWidth() == 270,
          str(right_scroll.parent().minimumWidth()))
    check('A6d 右面板 max 宽 430',
          right_scroll.parent().maximumWidth() == 430)

# ---------- A7 视口透明（::viewport 选择器形式，不级联到内容子树） ----------
if right_scroll:
    ss = right_scroll.styleSheet() or ''
    check('A7a 视口透明用 ::viewport 选择器（防级联把按钮变黑）',
          'viewport' in ss and 'transparent' in ss, repr(ss))
    vp_ss = right_scroll.viewport().styleSheet() or ''
    check('A7b viewport 自身不再挂无选择器样式（旧写法会级联）',
          vp_ss == '', repr(vp_ss))

# ---------- A9 上一张/下一张按钮渲染非黑（回归：无选择器 QSS 级联曾把它们变黑块） ----------
win.resize(Config.WINDOW_WIDTH, Config.WINDOW_HEIGHT)
win.show()
app.processEvents()
app.processEvents()


def _center_brightness(btn, box=8):
    """按钮中心区域平均亮度（0-255）。黑块 <60，正常原生样式 ~200+。"""
    img = btn.grab().toImage()
    w_, h_ = img.width(), img.height()
    tot = n = 0
    for x in range(w_ // 2 - box, w_ // 2 + box):
        for y in range(h_ // 2 - box, h_ // 2 + box):
            c = img.pixelColor(x, y)
            tot += (c.red() + c.green() + c.blue()) / 3.0
            n += 1
    return tot / max(n, 1)


for name, b in (('prev_btn', win.prev_btn), ('next_btn', win.next_btn)):
    bright = _center_brightness(b)
    check('A9 %s 渲染亮度 > 150（黑块 <60）' % name, bright > 150,
          '%.0f' % bright)

win.hide()

# ---------- A3 小窗口不压扁 ----------
win.resize(800, 600)
win.show()
app.processEvents()
app.processEvents()
heights = [b.height() for b in win.bad_buttons]
check('A3a 小窗口下 6 个坏图按钮各保持 34px',
      all(h == 34 for h in heights), str(heights))
check('A3b bad_group 高度 ≥ 250（6×34 + 间距 + 标题）',
      win.bad_group.height() >= 250, str(win.bad_group.height()))
if right_scroll:
    rng = right_scroll.verticalScrollBar().maximum()
    check('A3c 右侧滚动条可滚（range > 0，内容完整不压缩）', rng > 0, str(rng))
check('A3d 大按钮高度 ≥ 40（good/useless/uncertain/submit 不被压）',
      all(b.height() >= 40 for b in (
          win.good_btn, win.useless_btn, win.uncertain_btn, win.submit_btn)),
      str([b.height() for b in (
          win.good_btn, win.useless_btn, win.uncertain_btn, win.submit_btn)]))

# ---------- A10 横向自适应：常见窗口宽度下不应出现横向裁切 ----------
# 中/右面板的横向滚动条是关掉的，内容最小宽度一旦超过视口，右侧内容就会被切掉。
# 回归背景：架构下拉框曾按最长选项取最小宽度（686px），把右栏顶到 748px，
# 1600 宽窗口下右侧内容整体显示不全。
for _width, _height in ((1600, 900), (1440, 810), (1366, 768),
                        (1280, 800), (1024, 768)):
    win.resize(_width, _height)
    app.processEvents()
    app.processEvents()
    for _tag, _scroll in (('中', mid_scroll), ('右', right_scroll)):
        if _scroll is None:
            continue
        _content = _scroll.widget()
        _need = _content.minimumSizeHint().width() if _content else 0
        _avail = _scroll.viewport().width()
        check('A10 %dx%d %s栏无横向裁切（需要 %d ≤ 视口 %d）'
              % (_width, _height, _tag, _need, _avail),
              _need <= _avail + 1)

# ---------- A4 恢复默认尺寸 ----------
win.resize(Config.WINDOW_WIDTH, Config.WINDOW_HEIGHT)
app.processEvents()
app.processEvents()
heights2 = [b.height() for b in win.bad_buttons]
check('A4 默认尺寸下坏图按钮仍 34px', all(h == 34 for h in heights2),
      str(heights2))

# ---------- A8 窗口最小尺寸（布局激活会用布局 min 覆盖显式 setMinimumHeight(500)） ----------
# 旧布局把它顶到 1073（即 setGeometry 警告里的 mintrack=1112）；
# 滚动区包裹后应回落到 ≤ 780。
check('A8 窗口最终 minimumHeight ≤ 780（布局 min 覆盖显式 500，旧值 1073）',
      win.minimumHeight() <= 780, str(win.minimumHeight()))

win.hide()
print('')
print('==== PASS %d / FAIL %d ====' % (PASS_COUNT[0], FAIL_COUNT[0]))
if FAILED_NAMES:
    print('FAILED: %s' % ', '.join(FAILED_NAMES))
sys.exit(1 if FAIL_COUNT[0] else 0)
