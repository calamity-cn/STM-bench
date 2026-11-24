# -*- coding: utf-8 -*-
"""二元分类：权重归一化 + 平衡准确率选模型 + 代价敏感阈值 回归测试。

用法:
  QT_QPA_PLATFORM=offscreen "python" ^
      scripts/test_binary_penalty.py

背景: 旧实现把好图类权重乘到 33 倍（等于学习率 ×33），训练在"全判好/全判坏"
之间震荡，且按 accuracy 选模型 → 永远选中"全判坏图"（好图 recall 0%）。
现在: ① 类权重归一化（均值为 1，保持比例、恢复梯度尺度）；
      ② 平衡准确率选模型/早停；③ 验证集上做代价敏感阈值校准
      （BINARY_GOOD_IMAGE_PENALTY = 好图误判代价倍数）。

覆盖:
  P1  惩罚系数 > 1（严格惩罚）
  P2  多分类权重 = 归一化 inverse-frequency（无惩罚）
  P3  二元权重 = 归一化 inverse-frequency，好图权重高于坏图
  P4  last_eval 记录 good_miss_cost / decision_threshold
  P5  显式 class_weight_multipliers 仍生效（实验用）
  P6  history 含逐轮平衡准确率
  P7  最佳模型 = 平衡准确率最高的 epoch（不再被 accuracy 骗）
  P8  _decide_index 遵守校准阈值（低于 0.5 也能判好图）
  P9  阈值随模型保存/加载
"""
import os
import sys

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


import tempfile

SBX = tempfile.mkdtemp(prefix='_penalty_')

from config import Config

# 本测试考察 CNN 后端的权重归一化 / 平衡准确率选模型 / 阈值逻辑；
# 二元默认后端已切到 GBDT（见 test_binary_gbdt.py），这里固定用 cnn。
# 关闭欠采样，权重预期才能直接按 inverse-frequency 核算
#（欠采样的单独行为由 test_binary_gbdt / verify_binary_fix 覆盖）。
Config.BINARY_MODEL_BACKEND = 'cnn'
Config.BINARY_TRAIN_BAD_RATIO = 0
# 关闭「好图召回下限」，让阈值完全由代价函数决定（下限单独测）
Config.BINARY_MIN_GOOD_RECALL = 0
Config.BINARY_BAD_AS_GOOD_PENALTY = 1.0

Config.REPORT_DIR = os.path.join(SBX, 'reports')
Config.MODEL_DIR = SBX
Config.MODEL_PATH = os.path.join(SBX, 'stm_classifier')

from models.stm_classifier import STMClassifierCNN
from core.training_manager import TrainingManager

check('P1 惩罚系数存在且严格（>1）',
      getattr(Config, 'BINARY_GOOD_IMAGE_PENALTY', 0) > 1,
      str(getattr(Config, 'BINARY_GOOD_IMAGE_PENALTY', None)))


def make_synthetic(n_good, n_bad, dim=307):
    rng = np.random.default_rng(0)
    feats = rng.normal(size=(n_good + n_bad, dim)).astype('float32')
    feats[:n_good, 0] += 1.0
    labels = ['好图片'] * n_good + ['坏图片'] * n_bad
    return feats.tolist(), labels


def normalized_if(labels, class_names):
    counts = np.bincount([class_names.index(l) for l in labels],
                         minlength=len(class_names)).astype(np.float32)
    counts[counts == 0] = 1.0
    weights = len(labels) / (len(class_names) * counts)
    cap = float(getattr(Config, 'CLASS_WEIGHT_CAP', 0) or 0)
    if cap > 0:
        weights = np.minimum(weights, cap)
    return weights / weights.mean()


# ======================================================================
print('\n[P2] 多分类：权重 = 归一化 inverse-frequency')
feats_m = make_synthetic(30, 90)[0]
labels_m = ['好图片'] * 30 + ['图像模糊'] * 90
tm_m = TrainingManager()
ok_m, msg_m = tm_m.train(feats_m, labels_m, verbose=0, architecture='light',
                         binary=False)
check('P2a 多分类训练成功', ok_m, msg_m[:120])
clf_m = tm_m.classifier
check('P2b 无 multipliers', clf_m.class_weight_multipliers == {})
expected_m = normalized_if(labels_m, clf_m.class_names)
actual_m = np.array(clf_m.last_eval['class_weights'], dtype=float)
check('P2c 权重 = 归一化 inverse-frequency',
      np.allclose(actual_m, expected_m, rtol=0.01),
      f'actual={np.round(actual_m, 3)} expected={np.round(expected_m, 3)}')
check('P2d 权重均值 ≈ 1（梯度尺度正常）',
      abs(float(actual_m.mean()) - 1.0) < 0.02, str(actual_m.mean()))
check('P2e 多分类无判定阈值', clf_m.last_eval.get('decision_threshold') is None)

# ======================================================================
print('\n[P3/P4/P6/P7] 二元：归一化权重 + 平衡准确率选模型 + 阈值')
feats_b, labels_b = make_synthetic(60, 240)
tm_b = TrainingManager()
ok_b, msg_b = tm_b.train(feats_b, labels_b, verbose=0, architecture='light',
                         binary=True)
check('P3a 二元训练成功', ok_b, msg_b[:120])
clf_b = tm_b.classifier
names_b = clf_b.class_names
ev_b = clf_b.last_eval

expected_b = normalized_if(labels_b, names_b)
actual_b = np.array(ev_b['class_weights'], dtype=float)
check('P3b 权重 = 归一化 inverse-frequency（不叠加超限惩罚）',
      np.allclose(actual_b, expected_b, rtol=0.01),
      f'actual={np.round(actual_b, 3)} expected={np.round(expected_b, 3)}')
good_i = names_b.index('好图片')
bad_i = names_b.index('坏图片')
check('P3c 好图类权重高于坏图类（不平衡补偿仍在）',
      actual_b[good_i] > actual_b[bad_i],
      f'good={actual_b[good_i]:.3f} bad={actual_b[bad_i]:.3f}')

check('P4a 记录好图误判代价',
      ev_b.get('good_miss_cost') == Config.BINARY_GOOD_IMAGE_PENALTY,
      str(ev_b.get('good_miss_cost')))
check('P4b 记录校准后的判定阈值',
      ev_b.get('decision_threshold') is not None
      and 0.0 < ev_b['decision_threshold'] < 1.0,
      str(ev_b.get('decision_threshold')))

check('P6a 记录最佳平衡准确率',
      ev_b.get('best_balanced_acc') is not None
      and 0 <= ev_b['best_balanced_acc'] <= 1,
      str(ev_b.get('best_balanced_acc')))
hist_bal = clf_b.training_history.get('val_balanced_accuracy') or []
hist_acc = clf_b.training_history.get('accuracy') or []
check('P6b 逐轮平衡准确率与 epoch 数一致',
      len(hist_bal) == len(hist_acc) and len(hist_bal) > 0,
      f'{len(hist_bal)} vs {len(hist_acc)}')
if hist_bal:
    best_by_balanced = int(np.argmax(hist_bal)) + 1
    check('P7 最佳模型 = 平衡准确率最高的 epoch',
          ev_b['best_epoch'] == best_by_balanced,
          f"best_epoch={ev_b['best_epoch']} argmax={best_by_balanced}")

# ======================================================================
print('\n[P8] 判定阈值生效（p(好图) 不足 0.5 也能判好）')
clf_t = STMClassifierCNN(architecture='light')
clf_t.class_names = ['坏图片', '好图片']
good_idx = 1
clf_t.decision_threshold = 0.30
probs = np.array([0.62, 0.38])          # argmax 会判坏图
check('P8a 阈值 0.30：p(好图)=0.38 → 判好图',
      clf_t._decide_index(probs) == good_idx,
      str(clf_t._decide_index(probs)))
clf_t.decision_threshold = 0.50
check('P8b 阈值 0.50：p(好图)=0.38 → 判坏图',
      clf_t._decide_index(probs) == 1 - good_idx,
      str(clf_t._decide_index(probs)))
clf_t.decision_threshold = None
check('P8c 无阈值时退回 argmax', clf_t._decide_index(probs) == 0)

# ======================================================================
print('\n[P9] 阈值随模型保存/加载')
clf_b.save_model(os.path.join(SBX, 'threshold_model'))
reloaded = STMClassifierCNN()
check('P9a 加载成功', reloaded.load_model(os.path.join(SBX, 'threshold_model')))
check('P9b 阈值已恢复',
      reloaded.decision_threshold == ev_b['decision_threshold'],
      f'{reloaded.decision_threshold} vs {ev_b["decision_threshold"]}')

# ======================================================================
print('\n[P5] 显式 multipliers 仍生效（实验用）')
feats_s, labels_s = make_synthetic(40, 40)
labels_s = ['好图片'] * 40 + ['图像模糊'] * 40
clf_s = STMClassifierCNN(architecture='light', epochs=2,
                         class_weight_multipliers={'图像模糊': 2.5})
ok_s, _ = clf_s.train(feats_s, labels_s, verbose=0)
check('P5a 显式 multipliers 训练成功', ok_s)
actual_s = np.array(clf_s.last_eval['class_weights'], dtype=float)
blur_i = clf_s.class_names.index('图像模糊')
other_i = 1 - blur_i
check('P5b 指定类权重比例 = 2.5',
      np.isclose(actual_s[blur_i] / actual_s[other_i], 2.5, rtol=0.02),
      f'{actual_s[blur_i] / actual_s[other_i]:.3f}')
check('P5c 归一化后均值仍为 1',
      abs(float(actual_s.mean()) - 1.0) < 0.02, str(actual_s.mean()))

# ======================================================================
print('\n' + '=' * 60)
print(f'PASS {len(PASS)} / {len(PASS) + len(FAIL)}')
if FAIL:
    print('FAILED:')
    for item in FAIL:
        print('  -', item)
    sys.exit(1)
print('ALL GREEN')
