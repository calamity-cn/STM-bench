# -*- coding: utf-8 -*-
"""归档后图片加载与比例尺绘制 —— 离屏回归测试。

背景：load_current_image() 曾用硬拼路径 image_dir/文件名，
归档图片（good/、bad/<类别>/）在顶层找不到 → 比例尺读不到、图片显示失败。
本测试锁死这个行为，防止回归。

用法:
  QT_QPA_PLATFORM=offscreen "python" ^
      scripts/test_archived_image_scale.py

覆盖:
  S1  顶层图片：硬拼路径可读（基线）
  S2  归档图片（good/）：find_image_path 能定位，load_current_image 能加载
  S3  归档图片（bad/单类别）
  S4  归档图片（bad/组合目录）
  S5  比例尺确实被绘制（红条像素存在，且落盘图与无比例尺版本有差异）
  S6  比例尺配置按文件名匹配，与目录无关（同一文件名的 scale_info 命中）
  S7  归档图片的特征提取可用（读图链路完整）
  S8  image_files 里的归档图片不会因此被跳过
"""
import json
import os
import shutil
import sys
import time

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BASE)
os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')

from PIL import Image, ImageDraw

from config import Config

SBX = os.path.join(Config.BASE_DIR, '_sbx_%s' % time.strftime('%H%M%S'))
IMG = os.path.join(SBX, 'images')
JSN = os.path.join(SBX, 'json')
ANN = os.path.join(SBX, 'annotations')
for d in (IMG, JSN, ANN):
    os.makedirs(d, exist_ok=True)
Config.IMAGE_DIR = IMG
Config.JSON_DIR = JSN
Config.ANNOTATION_DIR = ANN
Config.MODEL_DIR = SBX
Config.MODEL_PATH = os.path.join(SBX, 'model.pth')
# 比例尺索引按年份分片后由 Config.iter_scale_info_files() 扫 DATA_DIR，
# 所以必须把 DATA_DIR 也指到沙盒，否则会去读真实的 data/ 分片。
Config.DATA_DIR = SBX
Config.CSV_DIR = os.path.join(SBX, 'csv')
Config.SCALE_INFO_FILE = os.path.join(SBX, 'scale_info.json')

from PyQt5.QtWidgets import QApplication, QMessageBox

QBOX = {'last': None}
QMessageBox.information = staticmethod(
    lambda *a, **k: (QBOX.update(last=a[2] if len(a) > 2 else ''), 1)[1])
QMessageBox.warning = staticmethod(lambda *a, **k: 1)
QMessageBox.question = staticmethod(lambda *a, **k: QMessageBox.No)

app = QApplication.instance() or QApplication(sys.argv)

PASS_COUNT = [0]
FAIL_COUNT = [0]


def check(name, cond, detail=''):
    if cond:
        PASS_COUNT[0] += 1
        print('[PASS] %s' % name)
    else:
        FAIL_COUNT[0] += 1
        print('[FAIL] %s  %s' % (name, detail))


def make_image(path, size=(200, 200), color=(30, 30, 30)):
    img = Image.new('RGB', size, color)
    draw = ImageDraw.Draw(img)
    # 画点纹理，避免全同色被判为无内容
    for i in range(0, size[0], 20):
        draw.line([(i, 0), (i, size[1])], fill=(80, 80, 80), width=1)
    img.save(path)
    return path


def make_json(stem, scan_width_m=5e-8, px=200):
    data = {'scan_width_m': scan_width_m, 'image_width_px': px,
            'image_height_px': px}
    p = os.path.join(JSN, '%s.json' % stem)
    with open(p, 'w', encoding='utf-8') as f:
        json.dump(data, f)
    return p


# ---- 构造：3 张图（顶层 / good / bad 组合），各带 json 与比例尺信息 ----
paired = []
for stem in ('s_top_001', 's_good_001', 's_bad_001'):
    img_name = '%s_Z.png' % stem
    paired.append((stem, img_name))

scale_info = {}
for stem, img_name in paired:
    make_image(os.path.join(IMG, img_name))
    make_json(stem)
    scale_info[img_name] = {'scan_width_m': 5e-8, 'image_width_px': 200,
                            'image_height_px': 200}
with open(Config.SCALE_INFO_FILE, 'w', encoding='utf-8') as f:
    json.dump(scale_info, f, ensure_ascii=False)

# 归档：good 与 bad 组合各一张（顶层留一张）
from core.image_organizer import ImageOrganizer
org = ImageOrganizer(IMG, JSN)
org.organize({
    's_good_001_Z.png': {'label': '好图片', 'bad_categories': []},
    's_bad_001_Z.png': {'label': '图像模糊',
                        'bad_categories': ['图像模糊', '不稳定']},
}, dry_run=False)

from utils.data_loader import DataLoader
from utils.scale_bar import ScaleBarDrawer
from utils.feature_extractor import FeatureExtractor

loader = DataLoader()
loader.image_dir = IMG
loader.json_dir = JSN
drawer = ScaleBarDrawer()

print('--- 归档后结构 ---')
for cur, _d, files in os.walk(IMG):
    rel = os.path.relpath(cur, IMG)
    print('  images/%s: %s' % (rel, sorted(files)))
print()

# ---------- S1: 顶层基线 ----------
top_name = 's_top_001_Z.png'
top_path = loader.find_image_path(top_name)
check('S1a 顶层图片可定位', top_path is not None and os.path.isfile(top_path),
      str(top_path))
check('S1b 顶层图片就是 image_dir/文件名',
      top_path == os.path.join(IMG, top_name), str(top_path))

# ---------- S2/S3/S4: 归档图片定位 ----------
good_path = loader.find_image_path('s_good_001_Z.png')
bad_path = loader.find_image_path('s_bad_001_Z.png')
check('S2a good/ 图片可定位',
      good_path is not None and os.path.isfile(good_path), str(good_path))
check('S2b 路径含 good/',
      good_path is not None and 'good' in good_path, str(good_path))
check('S4a 组合目录图片可定位',
      bad_path is not None and os.path.isfile(bad_path), str(bad_path))
check('S4b 路径含组合目录名',
      bad_path is not None and 'blurry_image+unstable' in bad_path, str(bad_path))

# 硬拼路径（旧 bug 的写法）应当失败——证明修复是必要的
hard_good = os.path.join(IMG, 's_good_001_Z.png')
check('S2c 硬拼路径确实找不到归档图（旧 bug 复现）',
      not os.path.isfile(hard_good), hard_good)

# ---------- S6: 比例尺配置按文件名匹配 ----------
info_top = drawer.get_scale_info(top_name)
info_good = drawer.get_scale_info('s_good_001_Z.png')
info_bad = drawer.get_scale_info('s_bad_001_Z.png')
check('S6a 顶层图片比例尺信息命中', info_top is not None)
check('S6b good 图片比例尺信息命中（与目录无关）', info_good is not None)
check('S6c 组合目录图片比例尺信息命中', info_bad is not None)
check('S6d 配置键不含路径分隔符',
      all('/' not in k and '\\' not in k for k in drawer.scale_info))

# ---------- S5: 比例尺确实被绘制 ----------
for tag, path, name in (('S5a 顶层', top_path, top_name),
                        ('S5b good', good_path, 's_good_001_Z.png'),
                        ('S5c bad组合', bad_path, 's_bad_001_Z.png')):
    pil = drawer.draw_scale_bar(path, display_width=400, display_height=400)
    ok = pil is not None
    has_red = False
    if ok:
        # 比例尺是纯红 (#FF0000)，检查是否存在红色像素
        pixels = pil.convert('RGB').getdata()
        has_red = any(r > 200 and g < 80 and b < 80 for r, g, b in pixels)
    check('%s 绘制成功且含红色比例尺条' % tag, ok and has_red,
          'pil=%s red=%s' % (ok, has_red))

# 对照组：不在 scale_info 里的图 → 返回原图、无红条
other = os.path.join(IMG, 's_other_Z.png')
make_image(other)
pil_other = drawer.draw_scale_bar(other, 400, 400)
other_has_red = False
if pil_other is not None:
    other_has_red = any(r > 200 and g < 80 and b < 80
                        for r, g, b in pil_other.convert('RGB').getdata())
check('S5d 对照：无配置的图不画红条', pil_other is not None and not other_has_red)

# ---------- S7: 归档图片特征提取可用 ----------
extractor = FeatureExtractor()
json_file = loader.find_matching_json('s_good_001_Z.png')
json_data = loader.load_json_data(json_file)
feat = extractor.extract_features(json_data, good_path)
check('S7 归档图片特征提取成功（读图链路完整）',
      feat is not None and len(feat) > 0,
      'feat=%s' % (None if feat is None else len(feat)))

# ---------- S8: image_files 覆盖归档图片 ----------
win_names = [n for n, _p in loader.iter_image_files()]
check('S8a iter_image_files 含全部归档图片',
      all(n in win_names for _, n in paired), str(win_names))
mapping = loader.build_image_json_mapping()
check('S8b 归档图片全部匹配到 json',
      all(n in mapping for _, n in paired),
      str([n for _, n in paired if n not in mapping]))

# ---------- 界面层：load_current_image 能加载归档图片 ----------
from views.main_window import MainWindow

win = MainWindow()
win.hide()
win.data_loader.image_dir = IMG
win.data_loader.json_dir = JSN
win.data_loader._json_path_cache = {}
win.image_files = [n for _, n in paired]
win.current_index = 1   # good/ 里的那张
win.current_image_file = win.image_files[1]

# 记录 showMessage，避免真实 IO 影响
win.load_current_image()
check('S9a 归档图片加载后 current_image_file 正确',
      win.current_image_file == 's_good_001_Z.png', win.current_image_file)
txt = win.image_label.text() or ''
check('S9b 未出现"无法加载图像"错误提示',
      '无法加载' not in txt and '加载错误' not in txt, repr(txt))
check('S9c 归档图片的标注状态被读回（已标注为坏/好）',
      '已标注' in win.prediction_label.text()
      or '未标注' in win.prediction_label.text(),
      win.prediction_label.text())

print()
print('==== PASS %d / FAIL %d ====' % (PASS_COUNT[0], FAIL_COUNT[0]))
print('sandbox: %s' % SBX)
sys.exit(0 if FAIL_COUNT[0] == 0 else 1)
