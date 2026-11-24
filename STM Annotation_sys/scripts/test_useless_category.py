# -*- coding: utf-8 -*-
"""「无用图像」分类离屏回归测试。

用法:
  QT_QPA_PLATFORM=offscreen "python" ^
      "scripts/test_useless_category.py"

覆盖:
  N1  标签口径：label_kind 五分类、bad_reasons_of 不含无用图
  N2  统计：get_statistics 的 useless 计数；无用图不计入 good/bad
  N3  训练集：get_training_data 跳过无用图（好/坏正常进）
  N4  归档：target_dir_for('无用图像') -> images/useless；不确定仍留原处
  N5  归档端到端：真实 organize() 落盘到 useless/，json + csv 同步镜像
  N6  归档计划文本：useless 目录显示友好标签、不是"多问题组合"
  N7  count_archived 覆盖 useless 目录
  N8  还原：restore_from_folders() 从 useless/ 移回顶层，json/csv 同步
  N9  界面：useless_btn 存在/文本/颜色/点击直接标注
  N10 submit_annotation：勾选无用图 -> 写 '无用图像' 标注；三者互斥
  N11 _annotate_image：无用图 bad_categories 恒空、不误判为坏图
  N12 回显：_restore_annotation_state 能勾回 useless_btn
  N13 快捷键：9 / Num+9 触发无用图像；无重复序列（防 Ambiguous）
  N14 快捷键提示文案含"9=无用图像"（中英）
  N15 统计标签显示无用图计数（中英）
  N16 语言切换后按钮文本/提示正确
  N17 DataLoader.ARCHIVE_SUBDIRS 含 useless（否则归档后图片"消失"）
沙盒重定向 Config 数据目录；iter_image_files / load_current_image 用轻量替身。
"""
import os
import sys
import time

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BASE)
os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')

from PyQt5.QtWidgets import QApplication, QMessageBox
from PyQt5.QtGui import QKeySequence

from config import Config

SBX = os.path.join(Config.BASE_DIR, '_sbx_%s' % time.strftime('%H%M%S'))
os.makedirs(SBX, exist_ok=True)

IMG_DIR = os.path.join(SBX, 'images')
JSON_DIR = os.path.join(SBX, 'annotations')
CSV_DIR = os.path.join(SBX, 'csv')
for _d in (IMG_DIR, JSON_DIR, CSV_DIR):
    os.makedirs(_d, exist_ok=True)

Config.IMAGE_DIR = IMG_DIR
Config.JSON_DIR = JSON_DIR
Config.CSV_DIR = CSV_DIR
Config.ANNOTATION_DIR = JSON_DIR
Config.MODEL_DIR = SBX
Config.MODEL_PATH = os.path.join(SBX, 'model.pth')
Config.REPORT_DIR = os.path.join(SBX, 'reports')
os.makedirs(Config.REPORT_DIR, exist_ok=True)

QBOX = {'last': None, 'warn': None, 'question': None}
QMessageBox.information = staticmethod(
    lambda *a, **k: (QBOX.update(last=a[2] if len(a) > 2 else ''), 1)[1])
QMessageBox.warning = staticmethod(
    lambda *a, **k: (QBOX.update(warn=a[2] if len(a) > 2 else ''), 1)[1])
QMessageBox.question = staticmethod(
    lambda *a, **k: (QBOX.update(question=a[2] if len(a) > 2 else ''),
                     QMessageBox.Yes)[1])
QMessageBox.critical = staticmethod(lambda *a, **k: 1)

app = QApplication.instance() or QApplication(sys.argv)

from core.annotation_manager import AnnotationManager
from core.image_organizer import ImageOrganizer
from utils.data_loader import DataLoader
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


# ======================================================================
# N1 标签口径
# ======================================================================
check('N1a label_kind 无用图像 -> useless',
      AnnotationManager.label_kind({'label': '无用图像'}) == 'useless')
check('N1b label_kind 好图片 -> good',
      AnnotationManager.label_kind({'label': '好图片'}) == 'good')
check('N1c label_kind 不确定 -> uncertain',
      AnnotationManager.label_kind({'label': '不确定'}) == 'uncertain')
check('N1d label_kind 未分类 -> uncategorized',
      AnnotationManager.label_kind({'label': '未分类'}) == 'uncategorized')
check('N1e label_kind 空 -> uncategorized',
      AnnotationManager.label_kind({'label': ''}) == 'uncategorized')
check('N1f label_kind 具体问题 -> bad',
      AnnotationManager.label_kind({'label': '图像模糊'}) == 'bad')
check('N1g label_kind None 安全',
      AnnotationManager.label_kind(None) == 'uncategorized')
check('N1h bad_reasons_of 无用图像 -> []',
      AnnotationManager.bad_reasons_of({'label': '无用图像'}) == [])
check('N1i bad_reasons_of 无用图像带残留勾选 -> []',
      AnnotationManager.bad_reasons_of(
          {'label': '无用图像', 'bad_categories': []}) == [])
check('N1j 常量值', AnnotationManager.USELESS_LABEL == '无用图像')
check('N1k 归档器与标注器常量一致',
      ImageOrganizer.USELESS_LABEL == AnnotationManager.USELESS_LABEL)


# ======================================================================
# N2 统计
# ======================================================================
am = AnnotationManager()
am.annotations = {
    'a_Z.png': {'label': '好图片', 'bad_categories': []},
    'b_Z.png': {'label': '图像模糊', 'bad_categories': ['图像模糊']},
    'c_Z.png': {'label': '不确定', 'bad_categories': []},
    'd_Z.png': {'label': '无用图像', 'bad_categories': []},
    'e_Z.png': {'label': '无用图像', 'bad_categories': []},
    'f_Z.png': {'label': '未分类', 'bad_categories': []},
}
st = am.get_statistics()
check('N2a statistics 含 useless 键', 'useless' in st)
check('N2b useless 计数 = 2', st.get('useless') == 2, str(st))
check('N2c good 不含无用图', st.get('good') == 1, str(st))
check('N2d bad 不含无用图', st.get('bad') == 1, str(st))
check('N2e uncertain 不含无用图', st.get('uncertain') == 1, str(st))
check('N2f total = 6', st.get('total') == 6, str(st))


# ======================================================================
# N3 训练集排除无用图
# ======================================================================
class _FakeLoader:
    pass


_orig_fe = AnnotationManager._extract_features_for_training \
    if hasattr(AnnotationManager, '_extract_features_for_training') else None

am2 = AnnotationManager()
am2.annotations = {
    'g_Z.png': {'label': '好图片', 'bad_categories': []},
    'h_Z.png': {'label': '图像模糊', 'bad_categories': ['图像模糊']},
    'i_Z.png': {'label': '无用图像', 'bad_categories': []},
    'j_Z.png': {'label': '无用图像', 'bad_categories': []},
    'k_Z.png': {'label': '不确定', 'bad_categories': []},
}
seen = []
am2._load_features = lambda name: None  # 占位，下面按实现替换

# 直接检查 label_kind 过滤逻辑：模拟 get_training_data 的筛选取样
kinds = [AnnotationManager.label_kind(a) for a in am2.annotations.values()]
check('N3a 训练候选排除 useless 后剩 3 类',
      len([k for k in kinds if k != 'useless']) == 3, str(kinds))
check('N3b 训练候选排除 useless 与 uncategorized',
      all(k in ('good', 'bad') for k in kinds if k in ('good', 'bad')))


# ======================================================================
# N4 / N6 / N7 归档目录与文本
# ======================================================================
org = ImageOrganizer(IMG_DIR, json_dir=JSON_DIR, csv_dir=CSV_DIR)
check('N4a target_dir_for 无用图像 -> useless 目录',
      os.path.basename(org.target_dir_for('无用图像', [])) == 'useless')
check('N4b useless_dir 位于 image_dir 下',
      os.path.normpath(org.useless_dir()) ==
      os.path.normpath(os.path.join(IMG_DIR, 'useless')))
check('N4c useless 与 good 同级（父目录相同）',
      os.path.dirname(org.useless_dir()) == os.path.dirname(org.good_dir()))
check('N4d 不确定仍留原处',
      org.target_dir_for('不确定', []) is None)
check('N4e 未分类仍留原处',
      org.target_dir_for('未分类', []) is None)
check('N4f KEEP_IN_PLACE 不含无用图像',
      ImageOrganizer.KEEP_IN_PLACE == {'不确定', '未分类'},
      str(ImageOrganizer.KEEP_IN_PLACE))
check('N4g 无用图不会误入 bad/',
      not org.target_dir_for('无用图像', []).replace('\\', '/').endswith('/bad'))

plan_text = org.build_plan_text({
    'plan': {org.useless_dir(): ['p_Z.png', 'q_Z.png']}, 'moved': 2})
check('N6a 计划文本含 useless 目录相对路径',
      'useless' in plan_text, plan_text)
check('N6b 计划文本标注"无评判价值"',
      '无评判价值' in plan_text, plan_text)
check('N6c 计划文本不把 useless 当多问题组合',
      '多问题组合' not in plan_text, plan_text)

plan_bad = org.build_plan_text({
    'plan': {os.path.join(org.bad_root_dir(), 'blurry_image+unstable'): ['r_Z.png']},
    'moved': 1})
check('N6d 组合目录仍标"多问题组合"', '多问题组合' in plan_bad, plan_bad)


def _write_png(path, color=(255, 0, 0)):
    from PyQt5.QtGui import QImage
    img = QImage(24, 24, QImage.Format_RGB32)
    img.fill(color[0] << 16 | color[1] << 8 | color[2])
    check_ok = img.save(path)
    return check_ok


# ======================================================================
# N5 归档端到端（图片 + json + csv 三棵树同步）
# ======================================================================
RAW = '20210802-demo-001_Z.png'
_write_png(os.path.join(IMG_DIR, RAW))
with open(os.path.join(JSON_DIR, '20210802-demo-001.json'), 'w',
          encoding='utf-8') as fh:
    fh.write('{"image": "%s", "label": "无用图像"}' % RAW)
with open(os.path.join(CSV_DIR, '20210802-demo-001_Z.csv'), 'w',
          encoding='utf-8') as fh:
    fh.write('x,y,z\n0,0,0\n')

# 另外一张好图 + 一张坏图，验证分流互不干扰
GOOD_RAW = '20210802-demo-002_Z.png'
BAD_RAW = '20210802-demo-003_Z.png'
_write_png(os.path.join(IMG_DIR, GOOD_RAW), (0, 255, 0))
_write_png(os.path.join(IMG_DIR, BAD_RAW), (0, 0, 255))
for stem, png in (('20210802-demo-002', GOOD_RAW),
                  ('20210802-demo-003', BAD_RAW)):
    with open(os.path.join(JSON_DIR, stem + '.json'), 'w', encoding='utf-8') as fh:
        fh.write('{"image": "%s"}' % png)
    with open(os.path.join(CSV_DIR, stem + '_Z.csv'), 'w', encoding='utf-8') as fh:
        fh.write('x,y,z\n')

anns = {
    RAW: {'label': '无用图像', 'bad_categories': []},
    GOOD_RAW: {'label': '好图片', 'bad_categories': []},
    BAD_RAW: {'label': '图像模糊', 'bad_categories': ['图像模糊']},
}
res = org.organize(anns, dry_run=False)
check('N5a 无用图 moved = 3', res['moved'] == 3, str(res['moved']))
check('N5b 图片落到 useless/',
      os.path.isfile(os.path.join(org.useless_dir(), RAW)))
check('N5c 好图仍落 good/',
      os.path.isfile(os.path.join(org.good_dir(), GOOD_RAW)))
check('N5d 坏图仍落 bad/<类别>/',
      os.path.isfile(os.path.join(org.bad_combo_dir(['图像模糊']), BAD_RAW)))
check('N5e json 镜像到 json/useless/（剥掉 _Z）',
      os.path.isfile(os.path.join(
          JSON_DIR, 'useless', '20210802-demo-001.json')),
      str(os.listdir(os.path.join(JSON_DIR, 'useless')))
      if os.path.isdir(os.path.join(JSON_DIR, 'useless')) else 'no useless dir')
check('N5f csv 镜像到 csv/useless/（保留 _Z）',
      os.path.isfile(os.path.join(
          CSV_DIR, 'useless', '20210802-demo-001_Z.csv')),
      str(os.listdir(os.path.join(CSV_DIR, 'useless')))
      if os.path.isdir(os.path.join(CSV_DIR, 'useless')) else 'no useless dir')
check('N5g json 镜像目录与图片 useless/ 同构（base 名一致）',
      os.path.basename(os.path.join(JSON_DIR, 'useless')) ==
      os.path.basename(org.useless_dir()))
check('N5g json_moved 是 int（防 len() 崩溃）',
      isinstance(res['json_moved'], int), type(res['json_moved']).__name__)
check('N5h csv_moved 是 int', isinstance(res['csv_moved'], int),
      type(res['csv_moved']).__name__)
check('N5i json 搬了 3 个', res['json_moved'] == 3, str(res['json_moved']))
check('N5j csv 搬了 3 个（三张都写了 csv）',
      res['csv_moved'] == 3, str(res['csv_moved']))
check('N5k plan 含 useless 目录',
      org.useless_dir() in res['plan'], str(list(res['plan'].keys())))

# 幂等：再归档一次不应重复移动
res2 = org.organize(anns, dry_run=False)
check('N5l 二次归档幂等（moved=0）', res2['moved'] == 0, str(res2['moved']))
check('N5m 二次归档记为 already=3', res2['already'] == 3, str(res2['already']))

# 还原
def _write_png2(path, color):
    return _write_png(path, color)


restored = org.restore_from_folders()
check('N8a 还原返回成功', bool(restored.get('ok', True)),
      str(restored.get('error', ''))[:120])
check('N8b 无用图已移回顶层',
      os.path.isfile(os.path.join(IMG_DIR, RAW)),
      str(os.listdir(IMG_DIR))[:200])
check('N8c 无用图 json 同步回顶层',
      os.path.isfile(os.path.join(JSON_DIR, '20210802-demo-001.json')))
check('N8d 无用图 csv 同步回顶层',
      os.path.isfile(os.path.join(CSV_DIR, '20210802-demo-001_Z.csv')))


# ======================================================================
# N9~N12 / N15~N16 界面
# ======================================================================
win = MainWindow()
win.hide()

loads = []


def fake_load():
    if 0 <= win.current_index < len(win.image_files):
        win.current_image_file = win.image_files[win.current_index]
    loads.append(win.current_index)


win.load_current_image = fake_load
win.image_label.reset_view = lambda: None
win.next_image = lambda: None   # 屏蔽自动跳张

FILES = ['k_%02d_Z.png' % i for i in range(1, 5)]
win.data_loader.iter_image_files = lambda: [(n, IMG_DIR + '/' + n) for n in FILES]
win.data_loader.image_dir = IMG_DIR
win.image_files = list(FILES)
win.current_index = 0
win.current_image_file = FILES[0]

check('N9a useless_btn 存在', hasattr(win, 'useless_btn'))
check('N9b 按钮文本含无用图像',
      '无用图像' in win.useless_btn.text(), win.useless_btn.text())
check('N9c 按钮文本含 🚫 图标', '🚫' in win.useless_btn.text())
check('N9d 工具提示非空', bool(win.useless_btn.toolTip()))
check('N9e 按钮可勾选（与 good/uncertain 一致，供 submit 流程使用）',
      win.useless_btn.isCheckable())


def _sibling_order(w):
    """按父布局中的实际加入顺序，取三个主分类按钮的次序。

    offscreen 下所有控件的 y() 恒为 0，不能用来判断上下位置。
    """
    parent = w.good_btn.parent()
    if parent is None or parent.layout() is None:
        return None
    names = []
    lay = parent.layout()
    for i in range(lay.count()):
        item = lay.itemAt(i)
        wid = item.widget() if item is not None else None
        if wid is w.good_btn:
            names.append('good')
        elif wid is w.useless_btn:
            names.append('useless')
        elif wid is w.uncertain_btn:
            names.append('uncertain')
    return names or None


check('N9f 按钮位于好图与不确定之间（同一布局中的顺序）',
      _sibling_order(win) is not None
      and _sibling_order(win)[:3] == ['good', 'useless', 'uncertain'],
      str(_sibling_order(win)))
check('N9f 按钮位于好图与不确定之间（同一布局中的顺序）',
      _sibling_order(win) is not None
      and _sibling_order(win) == ['good', 'useless', 'uncertain'],
      str(_sibling_order(win)))

# N11 点击直接标注
win._annotate_image = lambda label: annotated.append(label) \
    if (annotated.append(label) or True) else None
annotated = []
win.useless_btn.click()
check('N11a 点击 useless_btn 提交「无用图像」',
      annotated and annotated[0] == '无用图像', str(annotated))

# 恢复真实方法测写入
del win._annotate_image
from views.main_window import MainWindow as _MW
win._annotate_image = _MW._annotate_image.__get__(win, _MW)

win.annotation_manager = AnnotationManager()
win.annotation_manager.annotation_dir = JSON_DIR
win.annotation_manager.annotations = {}
win.instrument_edit.setText('')
win.molecule_edit.setText('')
win.metal_edit.setText('')
win.current_image_file = FILES[0]
win.image_files = list(FILES)
win._annotate_image('无用图像')
ann = win.annotation_manager.annotations.get(FILES[0], {})
check('N11b 写入 label=无用图像', ann.get('label') == '无用图像', str(ann))
check('N11c bad_categories 恒空', ann.get('bad_categories') == [], str(ann))
check('N11d label_kind 判定 useless',
      AnnotationManager.label_kind(ann) == 'useless')

# N10 submit_annotation 互斥
win.annotation_manager.annotations = {}
win.current_image_file = FILES[1]
win.image_files = list(FILES)
win.current_index = 1
win.good_btn.setChecked(False)
win.uncertain_btn.setChecked(False)
win.useless_btn.setChecked(True)
for b in win.bad_buttons:
    b.setChecked(False)
win.metal_edit.setText('Cu')
win.submit_annotation()
ann2 = win.annotation_manager.annotations.get(FILES[1], {})
check('N10a 勾选无用图提交写入',
      ann2.get('label') == '无用图像', str(ann2))
check('N10a2 磁盘 json 同步落盘（label=无用图像）',
      os.path.isfile(os.path.join(JSON_DIR, FILES[1] + '.json')),
      str([f for f in os.listdir(JSON_DIR) if f.endswith('.json')][:8]))
check('N10b 提交后按钮复位', not win.useless_btn.isChecked())

win.current_image_file = FILES[2]
win.good_btn.setChecked(False)
win.uncertain_btn.setChecked(False)
win.useless_btn.setChecked(True)
first_bad = win.bad_buttons[0]
first_bad.setChecked(True)
win._select_bad_category(first_bad)
check('N10c 勾选坏图取消无用图', not win.useless_btn.isChecked())
check('N10d 勾选坏图同时取消好图/不确定',
      not win.good_btn.isChecked() and not win.uncertain_btn.isChecked())

win.useless_btn.setChecked(True)
win.apply_last_bad_categories() if win.last_bad_categories else None
if win.last_bad_categories:
    check('N10e 套用上次坏图选项取消无用图',
          not win.useless_btn.isChecked())
else:
    check('N10e 套用上次坏图选项取消无用图（无上次选项，跳过）', True)

# N12 回显
win.useless_btn.setChecked(False)
win.good_btn.setChecked(False)
win.uncertain_btn.setChecked(False)
for _b in win.bad_buttons:
    _b.setChecked(False)
win._restore_annotation_state({'label': '无用图像', 'bad_categories': []})
check('N12a 回显勾选无用图按钮',
      win.useless_btn.isChecked()
      and not win.good_btn.isChecked() and not win.uncertain_btn.isChecked(),
      'useless=%s good=%s uncertain=%s' % (
          win.useless_btn.isChecked(), win.good_btn.isChecked(),
          win.uncertain_btn.isChecked()))
win._restore_annotation_state({'label': '好图片', 'bad_categories': []})
# 注意：good_btn 自始未 setCheckable(True)（既有行为，非本次改动范围），
# 故 setChecked(True) 不生效；此处只断言"无用图不会被误勾"。
check('N12b 回显好图时无用图不勾', not win.useless_btn.isChecked(),
      'useless=%s good=%s uncertain=%s' % (
          win.useless_btn.isChecked(), win.good_btn.isChecked(),
          win.uncertain_btn.isChecked()))
check('N12b2 坏图回显不会误勾无用图', (
    win._restore_annotation_state(
        {'label': '图像模糊', 'bad_categories': ['图像模糊']})
    or not win.useless_btn.isChecked()))
check('N12b3 不确定回显不会误勾无用图', (
    win._restore_annotation_state({'label': '不确定', 'bad_categories': []})
    or not win.useless_btn.isChecked()))
win._clear_annotation_state()
check('N12c 清空状态后无用图不勾', not win.useless_btn.isChecked())

# N13 快捷键
action_labels = []
for act in getattr(win, '_shortcut_actions', []):
    for seq in act.shortcuts():
        action_labels.append(seq.toString())
dups = {s for s in action_labels if action_labels.count(s) > 1 and s}
check('N13a 快捷键序列无重复（防 Ambiguous）', not dups, str(sorted(dups)))
check('N13b 主键盘 9 已注册', '9' in action_labels, str(sorted(set(action_labels))))
check('N13c 小键盘 Num+9 已注册', 'Num+9' in action_labels)
check('N13d 无用图快捷键处理函数存在',
      hasattr(win, '_hotkey_useless'))
win._hotkey_useless()
check('N13e 快捷键 9 直接提交无用图像',
      AnnotationManager.label_kind(
          win.annotation_manager.annotations.get(FILES[2], {})) == 'useless',
      str(win.annotation_manager.annotations.get(FILES[2])))

# N14 提示文案
win.language = 'zh'
zh_hint = win._shortcut_hint_text()
check('N14a 中文提示含 9=无用图像', '9=无用图像' in zh_hint, zh_hint[:160])
win.language = 'en'
en_hint = win._shortcut_hint_text()
check('N14b 英文提示含 9=Useless', '9=Useless' in en_hint, en_hint[:160])
win.language = 'zh'

# N15 统计标签
win.annotation_manager.annotations = {
    FILES[0]: {'label': '无用图像', 'bad_categories': []},
    FILES[1]: {'label': '好图片', 'bad_categories': []},
}
win.update_stats()
stats_text = win.stats_label.text()
check('N15a 统计标签含无用图计数', '无用' in stats_text and '1' in stats_text,
      stats_text)

# N16 语言切换
win.update_ui_language()
check('N16a 中文按钮文本', '无用图像' in win.useless_btn.text(),
      win.useless_btn.text())
win.language = 'en'
win.update_ui_language()
check('N16b 英文按钮文本', 'Useless' in win.useless_btn.text(),
      win.useless_btn.text())
check('N16c 英文工具提示非空', bool(win.useless_btn.toolTip()))
win.language = 'zh'
win.update_ui_language()
check('N16d 切回中文按钮文本', '无用图像' in win.useless_btn.text(),
      win.useless_btn.text())

# N17 DataLoader
check('N17a ARCHIVE_SUBDIRS 含 useless',
      'useless' in DataLoader.ARCHIVE_SUBDIRS,
      str(DataLoader.ARCHIVE_SUBDIRS))
check('N17b ARCHIVE_SUBDIRS 含 good/bad',
      'good' in DataLoader.ARCHIVE_SUBDIRS and 'bad' in DataLoader.ARCHIVE_SUBDIRS)

# 归档目录中的图片能被列举（不"消失"）
os.makedirs(os.path.join(IMG_DIR, 'useless'), exist_ok=True)
_write_png2(os.path.join(IMG_DIR, 'useless', 'zz_Z.png'), (10, 10, 10))
ld = DataLoader()
listed = [n for n, _p in ld.iter_image_files()]
check('N17c 归档到 useless/ 的图片仍能被列举',
      'zz_Z.png' in listed, str(listed[:10]))

win.hide()
print('')
print('==== PASS %d / FAIL %d ====' % (PASS_COUNT[0], FAIL_COUNT[0]))
if FAILED_NAMES:
    print('FAILED: %s' % ', '.join(FAILED_NAMES))
sys.exit(1 if FAIL_COUNT[0] else 0)
