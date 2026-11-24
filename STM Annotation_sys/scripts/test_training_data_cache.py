# -*- coding: utf-8 -*-
"""训练数据"只读已标注 + 特征缓存"回归测试。

用法:
  QT_QPA_PLATFORM=offscreen "python" ^
      scripts/test_training_data_cache.py

覆盖:
  A  只遍历已标注图片：未标注图片不读图、不提取特征
  B  标签抽取：好图 / 不确定 / 坏图（优先 bad_categories）/ 未分类跳过
  C  无用图像不进入训练集
  D  特征缓存：第二次调用零新提取；npz 落盘
  E  缓存失效：图片 mtime 变化后只重算那一张
  F  features / labels 长度始终一致（坏图无 bad_categories 时不能掉标签）
  G  归档子目录（good/、bad/<类别>/）里的图片仍被找到
沙盒重定向 Config 的数据目录，特征提取用替身（不读真实图像）。
"""
import os
import shutil
import sys
import time

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BASE)
os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')

import numpy as np

from PyQt5.QtWidgets import QApplication

from config import Config

PASS = []
FAIL = []


def check(name, condition, detail=''):
    if condition:
        PASS.append(name)
        print(f'  PASS  {name}')
    else:
        FAIL.append(f'{name} {detail}')
        print(f'  FAIL  {name}  {detail}')


# ======================================================================
# 沙盒
# ======================================================================
SBX = os.path.join(Config.BASE_DIR, '_sbx_%s' % time.strftime('%H%M%S'))
IMG_DIR = os.path.join(SBX, 'images')
JSON_DIR = os.path.join(SBX, 'json')
ANN_DIR = os.path.join(SBX, 'annotations')
CACHE_DIR = os.path.join(SBX, 'cache')
for _d in (IMG_DIR, JSON_DIR, ANN_DIR, CACHE_DIR):
    os.makedirs(_d, exist_ok=True)

Config.IMAGE_DIR = IMG_DIR
Config.JSON_DIR = JSON_DIR
Config.ANNOTATION_DIR = ANN_DIR
Config.CSV_DIR = os.path.join(SBX, 'csv')
Config.CACHE_DIR = CACHE_DIR
Config.MODEL_DIR = SBX
Config.MODEL_PATH = os.path.join(SBX, 'model')
Config.REPORT_DIR = os.path.join(SBX, 'reports')
os.makedirs(Config.CSV_DIR, exist_ok=True)
os.makedirs(Config.REPORT_DIR, exist_ok=True)

app = QApplication.instance() or QApplication(sys.argv)

from utils.feature_extractor import FeatureExtractor
import core.annotation_manager as annotation_module

# 特征提取替身：记录调用次数，返回定长向量
EXTRACTED = []
FEATURE_DIM = 307


def _fake_extract(self, json_data, image_path=None):
    EXTRACTED.append(os.path.basename(image_path or ''))
    vector = np.zeros(FEATURE_DIM, dtype=np.float32)
    vector[0] = float(len(EXTRACTED))
    return vector


FeatureExtractor.extract_features = _fake_extract


def make_pair(stem, label=None, bad_categories=None, image_dir=None,
              json_stem=None):
    """在沙盒里造一张图 + 一份参数 JSON（可选标注）。"""
    image_dir = image_dir or IMG_DIR
    os.makedirs(image_dir, exist_ok=True)
    image_name = f'{stem}_Z.png'
    with open(os.path.join(image_dir, image_name), 'wb') as handle:
        handle.write(b'\x89PNG\r\n\x1a\n' + stem.encode('ascii'))
    with open(os.path.join(JSON_DIR, f'{json_stem or stem}.json'), 'w',
              encoding='utf-8') as handle:
        handle.write('{"image": "%s"}' % image_name)
    if label is not None:
        annotation = {'image': image_name, 'label': label,
                      'bad_categories': bad_categories or []}
        import json as _json
        with open(os.path.join(ANN_DIR, f'{image_name}.json'), 'w',
                  encoding='utf-8') as handle:
            _json.dump(annotation, handle, ensure_ascii=False)
    return image_name


# 已标注样本：好图 / 不确定 / 坏图（带原因）/ 坏图（只有主标签）/ 无用 / 未分类
make_pair('a-good', '好图片')
make_pair('b-uncertain', '不确定')
make_pair('c-bad', '图像模糊', ['图像模糊', '扫描不稳定'])
make_pair('d-badlabel', '探针损坏')
make_pair('e-useless', '无用图像')
make_pair('f-empty', '')
# 完全未标注
make_pair('g-unlabeled')
make_pair('h-unlabeled')
# 归档里的图片（good/ 子目录）
make_pair('i-archived', '好图片', image_dir=os.path.join(IMG_DIR, 'good'))

from core.annotation_manager import AnnotationManager

manager = AnnotationManager()
annotated = set(manager.annotations)
print(f'[沙盒] 已加载标注 {len(annotated)} 份: {sorted(annotated)}')

# ======================================================================
# A / B / C 只读已标注 + 标签口径
# ======================================================================
EXTRACTED.clear()
features, labels = manager.get_training_data()

print('\n[A/B/C] 训练样本抽取')
check('A1 只产生 5 个训练样本（好2/不确定1/坏2）',
      len(features) == 5, f'got {len(features)}')
check('A2 未标注图片没有被读图提取特征',
      all('g-unlabeled' not in name and 'h-unlabeled' not in name
          for name in EXTRACTED), str(EXTRACTED))
check('A3 未分类（label 为空）被跳过',
      all('f-empty' not in name for name in EXTRACTED), str(EXTRACTED))
check('B1 坏图优先用 bad_categories[0] 作为类别', '图像模糊' in labels,
      str(labels))
check('B2 坏图没有 bad_categories 时回退到主标签', '探针损坏' in labels,
      str(labels))
check('B3 不确定单独成类', '不确定' in labels, str(labels))
check('B4 好图片计数 2（含归档目录里的那张）', labels.count('好图片') == 2,
      str(labels))
check('C1 无用图像不进入训练集', '无用图像' not in labels, str(labels))
check('F1 features/labels 长度一致', len(features) == len(labels),
      f'{len(features)} vs {len(labels)}')
check('F2 特征维度正确', all(len(f) == FEATURE_DIM for f in features))
check('G1 归档 good/ 下的图片被找到', 'i-archived_Z.png' in EXTRACTED,
      str(EXTRACTED))
first_round = len(EXTRACTED)
check('G2 首次调用提取 5 张（无缓存）', first_round == 5, f'got {first_round}')

# ======================================================================
# D 缓存命中
# ======================================================================
print('\n[D] 特征缓存')
EXTRACTED.clear()
features2, labels2 = manager.get_training_data()
check('D1 第二次训练零新提取', len(EXTRACTED) == 0, str(EXTRACTED))
check('D2 两次结果完全一致',
      len(features2) == len(features) and labels2 == labels)
cache_path = os.path.join(Config.CACHE_DIR, manager.TRAINING_CACHE_NAME)
check('D3 缓存文件已落盘', os.path.isfile(cache_path), cache_path)

# ======================================================================
# E 缓存失效（只重算改动的那一张）
# ======================================================================
print('\n[E] 缓存失效')
image_path = os.path.join(IMG_DIR, 'a-good_Z.png')
stamp = os.path.getmtime(image_path)
os.utime(image_path, (stamp + 10, stamp + 10))
EXTRACTED.clear()
features3, labels3 = manager.get_training_data()
check('E1 只重算被改动的 1 张', len(EXTRACTED) == 1, str(EXTRACTED))
check('E2 重算的是 a-good', EXTRACTED and 'a-good' in EXTRACTED[0],
      str(EXTRACTED))
check('E3 样本数不变', len(features3) == len(features))

# ======================================================================
# 汇总
# ======================================================================
print('\n' + '=' * 60)
print(f'PASS {len(PASS)} / {len(PASS) + len(FAIL)}')
if FAIL:
    print('FAILED:')
    for item in FAIL:
        print('  -', item)
    sys.exit(1)
print('ALL GREEN')
