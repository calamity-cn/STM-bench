# -*- coding: utf-8 -*-
"""复现用户崩溃路径：organize_images 完整流程（含弹窗文本构建）。

崩溃栈：main_window.py:2567 organize_images → build_plan_text → len(int)
本测试走真实 MainWindow.organize_images()，把弹窗打桩，确认不再抛异常。
"""
import json
import os
import sys
import time

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BASE)
os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
sys.stdout.reconfigure(encoding='utf-8')

from PIL import Image
from config import Config

SBX = os.path.join(Config.BASE_DIR, '_sbx_%s' % time.strftime('%H%M%S'))
IMG = os.path.join(SBX, 'images')
JSN = os.path.join(SBX, 'json')
CSV = os.path.join(SBX, 'csv')
ANN = os.path.join(SBX, 'annotations')
for d in (IMG, JSN, CSV, ANN):
    os.makedirs(d, exist_ok=True)
Config.IMAGE_DIR = IMG
Config.JSON_DIR = JSN
Config.CSV_DIR = CSV
Config.ANNOTATION_DIR = ANN
Config.MODEL_DIR = SBX
Config.MODEL_PATH = os.path.join(SBX, 'model.pth')
# 比例尺索引按年份分片后由 Config.iter_scale_info_files() 扫 DATA_DIR，
# 这里一并隔离，避免读到真实 data/ 下的分片。
Config.DATA_DIR = SBX
Config.SCALE_INFO_FILE = os.path.join(SBX, 'scale_info.json')

from PyQt5.QtWidgets import QApplication, QMessageBox, QDialog

app = QApplication.instance() or QApplication(sys.argv)

# 打桩：记录弹窗文本，不让模态框阻塞
CAPTURED = {'texts': [], 'exec_count': 0}


class FakeMsgBox:
    """替代 QMessageBox 实例：addButton / exec_ / clickedButton 全部可控。"""

    def __init__(self, *args, **kwargs):
        self._buttons = []

    def setWindowTitle(self, *a):
        pass

    def setIcon(self, *a):
        pass

    def setText(self, text):
        CAPTURED['texts'].append(text)

    def setDetailedText(self, *a):
        pass

    def addButton(self, *a, **k):
        btn = object()
        self._buttons.append(btn)
        return btn

    def exec_(self):
        CAPTURED['exec_count'] += 1
        return 0

    def clickedButton(self):
        return None   # 不点"还原"，避免进入还原分支


QMessageBox.__init__ = FakeMsgBox.__init__
QMessageBox.setWindowTitle = FakeMsgBox.setWindowTitle
QMessageBox.setIcon = FakeMsgBox.setIcon
QMessageBox.setText = FakeMsgBox.setText
QMessageBox.setDetailedText = FakeMsgBox.setDetailedText
QMessageBox.addButton = FakeMsgBox.addButton
QMessageBox.exec_ = FakeMsgBox.exec_
QMessageBox.clickedButton = FakeMsgBox.clickedButton
QMessageBox.warning = staticmethod(lambda *a, **k: 1)
QMessageBox.information = staticmethod(lambda *a, **k: 1)
QMessageBox.critical = staticmethod(
    lambda *a, **k: CAPTURED['texts'].append('CRITICAL: %s' % (a[2] if len(a) > 2 else '')))
QMessageBox.question = staticmethod(lambda *a, **k: QMessageBox.Yes)

# 确认对话框直接放行
def fake_confirm(self, organizer, preview):
    return True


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


# ---- 造数据：图片 + json + csv + 标注 ----
cases = [('c1', '好图片', []),
         ('c2', '图像模糊', ['图像模糊']),
         ('c3', '图像模糊', ['图像模糊', '不稳定']),
         ('c4', '不确定', [])]
for stem, label, cats in cases:
    img_name = '%s_Z.png' % stem
    Image.new('RGB', (80, 80), (40, 40, 40)).save(os.path.join(IMG, img_name))
    json.dump({'scan_width_m': 5e-8, 'image_width_px': 80},
              open(os.path.join(JSN, '%s.json' % stem), 'w'))
    # csv 与图片同 stem（保留 _Z），只换扩展名
    with open(os.path.join(CSV, '%s_Z.csv' % stem), 'w') as fh:
        fh.write('x,y\n0,0\n')
    json.dump({'image': img_name, 'label': label, 'bad_categories': cats},
              open(os.path.join(ANN, '%s.json' % img_name), 'w'))

# csv 目录里的全局元数据索引：归档时不能被搬走
META = os.path.join(CSV, 'sxm_z_metadata.json')
json.dump({('%s_Z.csv' % s): {'unit': 'nm'} for s, _, _ in cases},
          open(META, 'w'))

win = MainWindow()
win.hide()
win.data_loader.image_dir = IMG
win.data_loader.json_dir = JSN
win.data_loader._json_path_cache = {}
win.data_loader.image_json_map = {}
win.annotation_manager.data_loader.image_dir = IMG
win.annotation_manager.data_loader.json_dir = JSN
win.annotation_manager.load_all_annotations()
win._confirm_organize = fake_confirm.__get__(win, MainWindow)

print('--- 归档前 ---')
print('标注数:', len(win.annotation_manager.annotations))

# ---- 关键：调用真实的 organize_images（用户崩溃的入口） ----
crashed = None
try:
    win.organize_images()
except Exception as error:
    import traceback
    crashed = traceback.format_exc()

check('R1 organize_images 不再抛异常（原崩溃点）',
      crashed is None, str(crashed)[-400:] if crashed else '')

check('R2 弹窗已构建（文本被捕获）', CAPTURED['exec_count'] >= 1,
      'exec_count=%d' % CAPTURED['exec_count'])
joined = '\n'.join(CAPTURED['texts'])
check('R3 汇总文本含"归档完成"', '归档完成' in joined, joined[:200])
check('R4 汇总文本含 json 同步行', 'json' in joined, joined[:400])
check('R5 未出现 CRITICAL 错误',
      'CRITICAL' not in joined, joined[:200])

# ---- 归档结果落盘正确 ----
good_files = os.listdir(os.path.join(IMG, 'good'))
check('R6 good/ 有 1 张图', len(good_files) == 1, str(good_files))
check('R7 good/ 有 1 个 json',
      len(os.listdir(os.path.join(JSN, 'good'))) == 1,
      str(os.listdir(os.path.join(JSN, 'good'))))
check('R8 组合目录已建',
      os.path.isdir(os.path.join(IMG, 'bad', 'blurry_image+unstable')),
      str(os.listdir(os.path.join(IMG, 'bad'))))
check('R9 组合目录 json 同步',
      len(os.listdir(os.path.join(JSN, 'bad', 'blurry_image+unstable'))) == 1)
check('R10 不确定仍在顶层',
      os.path.isfile(os.path.join(IMG, 'c4_Z.png'))
      and os.path.isfile(os.path.join(JSN, 'c4.json')))

# ---- csv 侧（与 json 同口径）----
check('R11 汇总文本含 csv 同步行', 'csv' in joined, joined[:400])
check('R12 good/ 有 1 个 csv',
      len(os.listdir(os.path.join(CSV, 'good'))) == 1,
      str(os.listdir(os.path.join(CSV, 'good'))))
check('R13 组合目录 csv 同步',
      len(os.listdir(os.path.join(CSV, 'bad', 'blurry_image+unstable'))) == 1)
check('R14 不确定的 csv 仍在顶层',
      os.path.isfile(os.path.join(CSV, 'c4_Z.csv')))
check('R15 全局索引 sxm_z_metadata.json 留在顶层且未被搬走',
      os.path.isfile(META))
_csv_sub_non = []
for _cur, _d, _fs in os.walk(CSV):
    if os.path.abspath(_cur) == os.path.abspath(CSV):
        continue
    _csv_sub_non += [f for f in _fs if not f.lower().endswith('.csv')]
check('R16 csv 子目录里没有非 csv 文件', not _csv_sub_non, str(_csv_sub_non))

print()
print('--- 捕获的汇总文本 ---')
print(joined[:800])
print()
print('==== PASS %d / FAIL %d ====' % (PASS_COUNT[0], FAIL_COUNT[0]))
print('sandbox: %s' % SBX)
sys.exit(0 if FAIL_COUNT[0] == 0 else 1)
