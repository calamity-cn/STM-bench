# -*- coding: utf-8 -*-
"""二元分类（好图/坏图）模式回归测试。

用法:
  QT_QPA_PLATFORM=offscreen "python" ^
      scripts/test_binary_mode.py

覆盖:
  C1  Config.model_path_for_mode 两种模式路径不同
  D1  get_training_data(binary=True)：坏图合并为单一 '坏图片'，
      不确定/无用/未分类/未标注全部跳过
  D2  特征缓存两种口径共用（第二次调用零新提取）
  M1  TrainingManager：binary 训练保存到独立文件，load_model/has_model
      按模式区分，多分类模型不被覆盖
  U1  主窗口：二元按钮存在、勾选态持久化（QSettings）、切换后加载对应模型
  U2  train_model 端到端把 binary 传给 get_training_data 与 train
  U3  predict_current 二元分支：只报好/坏概率，不再列"可能原因"
"""
import os
import sys
import time

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BASE)
os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')

import numpy as np

PASS = []
FAIL = []


def check(name, condition, detail=''):
    if condition:
        PASS.append(name)
        print(f'  PASS  {name}')
    else:
        FAIL.append(f'{name} {detail}')
        print(f'  FAIL  {name}  {detail}')


from PyQt5.QtWidgets import QApplication, QMessageBox

app = QApplication.instance() or QApplication(sys.argv)

# 防止历史 QSettings 污染测试，也防止测试污染用户设置
from PyQt5.QtCore import QSettings
QSettings('STMAnnotation', 'STMAnnotationSys').setValue('model/binary_mode', False)

from config import Config
from utils.feature_extractor import FeatureExtractor

# ======================================================================
print('\n[C] 模型路径')
check('C1 两种模式模型路径不同',
      Config.model_path_for_mode(False) != Config.model_path_for_mode(True)
      and 'binary' in Config.model_path_for_mode(True))

# ======================================================================
# 沙盒数据（与 test_training_data_cache 同一套做法）
# ======================================================================
import tempfile

SBX = tempfile.mkdtemp(prefix='_binary_')
IMG_DIR = os.path.join(SBX, 'images')
JSON_DIR = os.path.join(SBX, 'json')
ANN_DIR = os.path.join(SBX, 'annotations')
os.makedirs(IMG_DIR, exist_ok=True)
os.makedirs(JSON_DIR, exist_ok=True)
os.makedirs(ANN_DIR, exist_ok=True)

Config.IMAGE_DIR = IMG_DIR
Config.JSON_DIR = JSON_DIR
Config.ANNOTATION_DIR = ANN_DIR
Config.CSV_DIR = os.path.join(SBX, 'csv')
os.makedirs(Config.CSV_DIR, exist_ok=True)
Config.MODEL_DIR = SBX
Config.MODEL_PATH = os.path.join(SBX, 'stm_classifier')
Config.REPORT_DIR = os.path.join(SBX, 'reports')
os.makedirs(Config.REPORT_DIR, exist_ok=True)

EXTRACTED = []


def _fake_extract(self, json_data, image_path=None):
    EXTRACTED.append(os.path.basename(image_path or ''))
    vector = np.zeros(307, dtype=np.float32)
    vector[0] = float(len(EXTRACTED))
    return vector


FeatureExtractor.extract_features = _fake_extract

import json as _json


def make_pair(stem, label=None, bad_categories=None):
    image_name = f'{stem}_Z.png'
    with open(os.path.join(IMG_DIR, image_name), 'wb') as handle:
        handle.write(b'\x89PNG\r\n\x1a\n' + stem.encode('ascii'))
    with open(os.path.join(JSON_DIR, f'{stem}.json'), 'w', encoding='utf-8') as handle:
        handle.write('{"image": "%s"}' % image_name)
    if label is not None:
        annotation = {'image': image_name, 'label': label,
                      'bad_categories': bad_categories or []}
        with open(os.path.join(ANN_DIR, f'{image_name}.json'), 'w',
                  encoding='utf-8') as handle:
            _json.dump(annotation, handle, ensure_ascii=False)
    return image_name


make_pair('a-good', '好图片')
make_pair('b-good', '好图片')
make_pair('c-bad-blur', '图像模糊', ['图像模糊'])
make_pair('d-bad-drift', '漂移', ['漂移'])
make_pair('e-bad-plain', '探针损坏')          # 无 bad_categories 的旧数据
make_pair('f-uncertain', '不确定')
make_pair('g-useless', '无用图像')
make_pair('h-empty', '')
make_pair('i-unlabeled')

from core.annotation_manager import AnnotationManager

manager = AnnotationManager()

print('\n[D] 训练数据（二元口径）')
EXTRACTED.clear()
features_b, labels_b = manager.get_training_data(binary=True)
from collections import Counter
counter_b = Counter(labels_b)
check('D1a 二元口径只剩 好/坏 两类',
      set(counter_b) == {'好图片', '坏图片'}, str(counter_b))
check('D1b 坏图（含不同原因/无原因）合并为 坏图片',
      counter_b['坏图片'] == 3, str(counter_b))
check('D1c 好图片计数 2', counter_b['好图片'] == 2, str(counter_b))
check('D1d 不确定不参与二元训练', '不确定' not in counter_b)
check('D1e 无用图像不参与', '无用图像' not in counter_b)
check('D1f 未分类/未标注不参与', len(labels_b) == 5, str(len(labels_b)))

EXTRACTED.clear()   # 只统计第二次（多分类）调用的提取量
features_m, labels_m = manager.get_training_data(binary=False)
# 缓存共用：5 张已缓存图片零提取，仅多分类口径新增的 f-uncertain 需要提取
check('D2a 特征缓存两种口径共用（第二次只提取新增的 f-uncertain）',
      len(EXTRACTED) == 1 and EXTRACTED[0] == 'f-uncertain_Z.png', str(EXTRACTED))
check('D2b 多分类口径保持坏图原因', '图像模糊' in labels_m and '漂移' in labels_m,
      str(Counter(labels_m)))

# ======================================================================
print('\n[M] TrainingManager 按模式存取')
from models.stm_classifier import STMClassifierCNN
from core.training_manager import TrainingManager


def make_synthetic(n_per_class=30, dim=307):
    rng = np.random.default_rng(0)
    feats = rng.normal(size=(n_per_class * 2, dim)).astype('float32')
    feats[:n_per_class, 0] += 1.0
    labels = ['好图片'] * n_per_class + ['坏图片'] * n_per_class
    return feats.tolist(), labels


feats, labels = make_synthetic()
tm = TrainingManager()
ok, msg = tm.train(feats, labels, verbose=0, architecture='light', binary=True)
check('M1a 二元训练成功', ok, msg[:100])
binary_prefix = Config.model_path_for_mode(True)
multi_prefix = Config.model_path_for_mode(False)
check('M1b 保存到独立二元模型文件',
      (os.path.exists(f'{binary_prefix}.pth')
       or os.path.exists(f'{binary_prefix}.pkl'))
      and not os.path.exists(f'{multi_prefix}.pth'),
      binary_prefix)
check('M1c has_model 按模式区分',
      tm.has_model(True) and not tm.has_model(False))
check('M1d training_stats 记录 binary',
      tm.training_stats.get('binary') is True, str(tm.training_stats))

# 多分类训练不应覆盖二元模型
feats_m = feats
labels_multi = ['好图片'] * 30 + ['图像模糊'] * 30
ok_m, msg_m = tm.train(feats_m, labels_multi, verbose=0,
                       architecture='light', binary=False)
check('M2a 多分类训练成功', ok_m, msg_m[:100])
check('M2b 多分类保存到架构专属文件，二元模型仍在',
      os.path.exists(f"{Config.model_path_for_arch('light')}.pth")
      and (os.path.exists(f'{binary_prefix}.pth')
           or os.path.exists(f'{binary_prefix}.pkl')))

check('M3a load_model(False) 载入多分类',
      tm.load_model(False) and set(tm.classifier.class_names) != {'好图片', '坏图片'})
check('M3b load_model(True) 载入二元',
      tm.load_model(True) and set(tm.classifier.class_names) == {'好图片', '坏图片'},
      str(getattr(tm.classifier, 'class_names', None)))

# ======================================================================
print('\n[M4] 多分类按架构独立存档（切架构可来回加载）')
import shutil
light_pth = f"{Config.model_path_for_arch('light')}.pth"
rn_pth = f"{Config.model_path_for_arch('resnet50')}.pth"
check('M4a light 架构存档落盘', os.path.exists(light_pth), light_pth)
clf_light = tm.classifier                      # M2 训练的 light 模型
ok_rn, msg_rn = tm.train(feats_m, labels_multi, verbose=0,
                         architecture='resnet50', binary=False)
check('M4b resnet50 训练成功', ok_rn, msg_rn[:100])
check('M4c 两个架构文件共存',
      os.path.exists(light_pth) and os.path.exists(rn_pth))
check('M4d 最新训练的 resnet50 被加载',
      tm.load_model(False)
      and getattr(tm.classifier, 'architecture', '') == 'resnet50',
      str(getattr(tm.classifier, 'architecture', None)))
# 两个架构在同一样本上给出不同预测 → 切换架构训练确实得到不同的模型
probes = feats_m[:12]
diff = sum(1 for f in probes
           if clf_light.predict(f)[0] != tm.classifier.predict(f)[0])
check('M4e 两种架构的模型预测确实不同', diff > 0, f'12 个样本中 {diff} 个不同')
os.utime(light_pth)                            # light 重新变新
tm_lt = TrainingManager()
check('M4f light 变新后被加载',
      tm_lt.load_model(False)
      and getattr(tm_lt.classifier, 'architecture', '') == 'light',
      str(getattr(tm_lt.classifier, 'architecture', None)))
check('M4g has_model(False) 识别架构存档',
      TrainingManager().has_model(False))

# ======================================================================
print('\n[U] 主窗口集成')
from views import main_window as mw_module
from views.main_window import MainWindow

boxes = []
QMessageBox.information = staticmethod(
    lambda *a, **k: boxes.append(a[2] if len(a) > 2 else ''))
QMessageBox.warning = staticmethod(
    lambda *a, **k: boxes.append(a[2] if len(a) > 2 else ''))
QMessageBox.critical = staticmethod(lambda *a, **k: 1)

win = MainWindow()
win.hide()
app.processEvents()

check('U1a 二元按钮存在且可勾选',
      hasattr(win, 'binary_mode_btn') and win.binary_mode_btn.isCheckable())
check('U1b 默认多分类模式', win.binary_mode is False
      and win.binary_mode_btn.isChecked() is False)

# 切到二元：无模型 → 预测按钮禁用；QSettings 持久化
win.binary_mode_btn.setChecked(True)
app.processEvents()
check('U1c 勾选后模式切换为二元', win.binary_mode is True)
check('U1d QSettings 已持久化',
      QSettings('STMAnnotation', 'STMAnnotationSys').value(
          'model/binary_mode', False, type=bool) is True)
# 沙盒里 M 段已训出二元模型，所以切到二元会正确加载并启用预测
check('U1e 切二元后按 has_model(True) 加载并启用预测',
      win.predict_btn.isEnabled() == tm.has_model(True),
      f'enabled={win.predict_btn.isEnabled()} has={tm.has_model(True)}')
# 二元模式下拉变成「模型后端」选择器：GBDT（推荐）+ 各 CNN 架构对照
from config import Config as _Cfg
n_items = 1 + len(_Cfg.AVAILABLE_ARCHITECTURES)
check('U1g 二元下拉为后端选择器（GBDT+CNN 各架构）',
      win.arch_combo.findData('binary:gbdt') >= 0
      and win.arch_combo.count() == n_items,
      f'count={win.arch_combo.count()}')
check('U1h 提示行说明 GBDT 后端',
      'GBDT' in win.arch_hint_label.text(),
      win.arch_hint_label.text()[:60])
check('U1h2 标签改为「模型后端」',
      '后端' in win.arch_label.text(), win.arch_label.text())

# 切回多分类（沙盒里有 M2 训练的多分类模型？——真实 MODEL_DIR 已重定向到 SBX）
win.binary_mode_btn.setChecked(False)
app.processEvents()
check('U1f 切回多分类并加载到多分类模型', win.binary_mode is False
      and win.predict_btn.isEnabled())
check('U1i 切回多分类后恢复架构列表',
      win.arch_combo.findData('resnet50') >= 0
      and win.arch_combo.findData('binary:gbdt') < 0,
      f'count={win.arch_combo.count()}')

# U2 train_model 端到端 binary 透传
captured = {}


def fake_get_training_data(progress_callback=None, use_cache=True, binary=False):
    captured['binary_data'] = binary
    if progress_callback:
        progress_callback(len(feats), len(feats))
    return feats, (labels if binary else labels_multi)


def fake_train(features, labels_, verbose=True, architecture=None,
               progress_callback=None, cancel_check=None, binary=False,
               binary_backend=None):
    captured['binary_train'] = binary
    captured['binary_backend'] = binary_backend
    if progress_callback:
        progress_callback(1, 1, 0.5, 0.5)
    return True, '训练完成(测试)'


win.annotation_manager.get_training_data = fake_get_training_data
win.training_manager.train = fake_train

# U2 binary 透传（直接同步调用 TrainingWorker.run()，不进 QThread：
# 之前的完整 UI 训练 + 等待循环在环境中会被杀，与功能无关）
win.binary_mode_btn.setChecked(True)
worker_b = mw_module.TrainingWorker(
    win.annotation_manager, win.training_manager,
    architecture='light', cancelled=[False], binary=True,
    binary_backend='cnn')
worker_b.run()
check('U2a 二元模式：binary 传给 get_training_data',
      captured.get('binary_data') is True, str(captured))
check('U2b binary 传给 train', captured.get('binary_train') is True,
      str(captured))
check('U2b2 binary_backend 传给 train',
      captured.get('binary_backend') == 'cnn', str(captured))

win.binary_mode_btn.setChecked(False)
worker_m = mw_module.TrainingWorker(
    win.annotation_manager, win.training_manager,
    architecture='light', cancelled=[False], binary=False)
worker_m.run()
check('U2c 多分类模式：binary=False 透传',
      captured.get('binary_data') is False and captured.get('binary_train') is False,
      str(captured))


# U3 predict_current 二元分支
class _StubClassifier:
    class_names = ['好图片', '坏图片']

    def predict_probabilities(self, features):
        return {'好图片': 0.3, '坏图片': 0.7}


win.binary_mode = True
win.training_manager.classifier = _StubClassifier()
win.training_manager.is_trained = True
win.current_json_data = {'scan_pixels': 304}
win.current_image_file = '20230106-Au(111)_1_021a-001_Z.png'
win.predict_current()
text = win.prediction_label.text()
check('U3a 二元预测只报好/坏概率', '坏图片' in text and '70.0%' in text, text)
check('U3b 二元预测不列可能原因', '可能原因' not in text, text)

win.binary_mode = False
win.predict_current()
text_multi = win.prediction_label.text()
check('U3c 多分类预测仍列可能原因', '可能原因' in text_multi, text_multi)

# 恢复用户设置，避免测试污染
QSettings('STMAnnotation', 'STMAnnotationSys').setValue('model/binary_mode', False)
QSettings('STMAnnotation', 'STMAnnotationSys').setValue(
    'model/architecture', 'resnet50')

# ======================================================================
print('\n' + '=' * 60)
print(f'PASS {len(PASS)} / {len(PASS) + len(FAIL)}')
if FAIL:
    print('FAILED:')
    for item in FAIL:
        print('  -', item)
    sys.exit(1)
print('ALL GREEN')
