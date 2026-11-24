# -*- coding: utf-8 -*-
"""二元 GBDT 后端回归测试（默认后端）。

用法:
  QT_QPA_PLATFORM=offscreen "python" ^
      scripts/test_binary_gbdt.py

覆盖:
  G1  默认后端 = gbdt
  G2  二元训练走 BinaryFeatureClassifier（不占 GPU）
  G3  保存为独立 .pkl，不影响多分类 .pth
  G4  结构化评估：AUC / 平衡准确率 / 代价敏感阈值
  G5  保存-加载往返（阈值、类别名）
  G6  预测：明显好/坏样本判定正确
  G7  训练报告与 JSON sidecar 正常（论文图数据源）
  G8  多分类仍走 CNN（后端切换不污染）
  G9  双后端共存：加载按文件修改时间取最新
  G10 保存不再清理另一后端文件
  G11 好图召回下限：越低越保守，坏图判好更少
  G12 特征裁剪（前 51 维）与多种子 bagging 生效并随模型持久化
"""
import json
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

SBX = tempfile.mkdtemp(prefix='_gbdt_')

from config import Config

Config.REPORT_DIR = os.path.join(SBX, 'reports')
Config.MODEL_DIR = SBX
Config.MODEL_PATH = os.path.join(SBX, 'stm_classifier')

from core.training_manager import TrainingManager
from models.binary_classifier import BinaryFeatureClassifier
from models.stm_classifier import STMClassifierCNN

check('G1 默认后端 = gbdt', Config.BINARY_MODEL_BACKEND == 'gbdt',
      Config.BINARY_MODEL_BACKEND)


def make_synthetic(n_good=200, n_bad=500, dim=307, seed=0, shift=2.2):
    """好图在特征 0/1 上偏移；shift 调小可造出更难分开的数据。"""
    rng = np.random.default_rng(seed)
    good = rng.normal(size=(n_good, dim)).astype(np.float32)
    good[:, 0] += shift
    good[:, 1] += shift * 0.55
    bad = rng.normal(size=(n_bad, dim)).astype(np.float32)
    feats = np.vstack([good, bad])
    labels = ['好图片'] * n_good + ['坏图片'] * n_bad
    return feats.tolist(), labels


feats, labels = make_synthetic()

# ======================================================================
print('\n[G2] 二元训练（GBDT）')
tm = TrainingManager()
ok, msg = tm.train(feats, labels, verbose=0, architecture='resnet50', binary=True)
check('G2a 训练成功', ok, msg[:120])
check('G2b 使用 BinaryFeatureClassifier',
      isinstance(tm.classifier, BinaryFeatureClassifier),
      type(tm.classifier).__name__)
check('G2c model_type 标记 BinaryGBDT',
      tm.training_stats.get('model_type') == 'BinaryGBDT')
check('G2d 报告里架构标注 GBDT',
      'GBDT' in str(tm.training_stats.get('architecture')),
      str(tm.training_stats.get('architecture')))

# ======================================================================
print('\n[G3] 模型文件')
binary_prefix = Config.model_path_for_mode(True)
multi_prefix = Config.model_path_for_mode(False)
check('G3a 二元保存为 .pkl',
      os.path.exists(f'{binary_prefix}.pkl'))
check('G3b 二元不产生 .pth', not os.path.exists(f'{binary_prefix}.pth'))
check('G3c 未污染多分类文件', not os.path.exists(f'{multi_prefix}.pth'))

# ======================================================================
print('\n[G4] 结构化评估')
ev = tm.classifier.last_eval or {}
check('G4a 记录 AUC 且明显高于随机',
      ev.get('auc', 0) > 0.8, str(ev.get('auc')))
check('G4b 平衡准确率 > 70%',
      ev.get('best_balanced_acc', 0) > 0.7, str(ev.get('best_balanced_acc')))
check('G4c 阈值在 (0,1) 且有记录',
      0 < (ev.get('decision_threshold') or 0) < 1,
      str(ev.get('decision_threshold')))
check('G4d 记录好图误判代价',
      ev.get('good_miss_cost') == Config.BINARY_GOOD_IMAGE_PENALTY,
      str(ev.get('good_miss_cost')))
check('G4e 分类报告与混淆矩阵齐全',
      bool(ev.get('report')) and bool(ev.get('confusion_matrix')))
check('G4f 好图召回明显 > 0',
      ev.get('report', {}).get('好图片', {}).get('recall', 0) > 0.6,
      str(ev.get('report', {}).get('好图片', {})))

# ======================================================================
print('\n[G5] 保存 / 加载')
check('G5a has_model(True)', tm.has_model(True))
check('G5b 多分类无模型', not tm.has_model(False))
tm2 = TrainingManager()
check('G5c load_model(True) 成功', tm2.load_model(True))
check('G5d 加载后仍是 GBDT',
      isinstance(tm2.classifier, BinaryFeatureClassifier),
      type(tm2.classifier).__name__)
check('G5e 阈值随模型恢复',
      tm2.classifier.decision_threshold == ev.get('decision_threshold'),
      f"{tm2.classifier.decision_threshold} vs {ev.get('decision_threshold')}")
check('G5f 类别名恢复', set(tm2.classifier.class_names) == {'好图片', '坏图片'})

# ======================================================================
print('\n[G6] 预测')
rng = np.random.default_rng(99)
good_sample = rng.normal(size=307).astype(np.float32)
good_sample[0] += 2.2
good_sample[1] += 1.2
bad_sample = rng.normal(size=307).astype(np.float32)
# 明显坏图：与好图特征方向相反（边界样本会被代价×8 的阈值放成好图，属预期）
bad_sample[0] -= 2.2
bad_sample[1] -= 1.2
pred_good, conf_good = tm2.predict(good_sample)
pred_bad, conf_bad = tm2.predict(bad_sample)
check('G6a 明显好图判为好图片', pred_good == '好图片', str(pred_good))
check('G6b 明显坏图判为坏图片', pred_bad == '坏图片', str(pred_bad))
batch = tm2.predict_batch([good_sample, bad_sample])
check('G6c 批量预测一致', batch[0][0] == '好图片' and batch[1][0] == '坏图片',
      str(batch))

# ======================================================================
print('\n[G7] 报告与论文图数据源')
report_path = tm.training_stats.get('report_path')
check('G7a 训练报告生成', report_path and os.path.exists(report_path),
      str(report_path))
json_path = os.path.join(Config.REPORT_DIR, 'training_result_latest.json')
check('G7b JSON sidecar 存在', os.path.exists(json_path))
data = {}
if os.path.exists(json_path):
    with open(json_path, encoding='utf-8') as handle:
        data = json.load(handle)
check('G7c sidecar 含 report/混淆矩阵/AUC',
      bool(data.get('eval', {}).get('report'))
      and bool(data.get('eval', {}).get('confusion_matrix'))
      and data.get('eval', {}).get('auc', 0) > 0.8)

# ======================================================================
print('\n[G8] 多分类仍走 CNN')
feats_m, labels_m = make_synthetic(60, 60)
labels_m = ['好图片'] * 60 + ['图像模糊'] * 60
tm_m = TrainingManager()
ok_m, msg_m = tm_m.train(feats_m, labels_m, verbose=0, architecture='light',
                         binary=False)
check('G8a 多分类训练成功', ok_m, msg_m[:120])
check('G8b 多分类用 CNN', isinstance(tm_m.classifier, STMClassifierCNN),
      type(tm_m.classifier).__name__)

# ======================================================================
print('\n[G9] 双后端共存，按文件新旧加载')
# 造一个「能正常加载」的 CNN 二元模型：用刚训好的 CNN 直接写到二元路径。
tm_m.classifier.save_model(binary_prefix)
check('G9a CNN .pth 落盘', os.path.exists(f'{binary_prefix}.pth'))
tm_cnn = TrainingManager()
check('G9b 最新的 CNN 被加载',
      tm_cnn.load_model(True)
      and isinstance(tm_cnn.classifier, STMClassifierCNN),
      type(tm_cnn.classifier).__name__)
tm.save_model(binary=True)          # GBDT 重新保存 → 成为最新
tm_g = TrainingManager()
check('G9c 再次加载返回 GBDT',
      tm_g.load_model(True)
      and isinstance(tm_g.classifier, BinaryFeatureClassifier),
      type(tm_g.classifier).__name__)
check('G9d 两种后端文件共存（互不删除）',
      os.path.exists(f'{binary_prefix}.pth')
      and os.path.exists(f'{binary_prefix}.pkl'))
check('G9e 阈值来自 GBDT 模型',
      tm_g.classifier.decision_threshold == ev.get('decision_threshold'),
      f"{tm_g.classifier.decision_threshold} vs {ev.get('decision_threshold')}")

# ======================================================================
print('\n[G10] 保存不再清理另一后端')
check('G10a GBDT .pkl 已保存', os.path.exists(f'{binary_prefix}.pkl'))
check('G10b CNN .pth 仍在', os.path.exists(f'{binary_prefix}.pth'))
check('G10c has_model(True)', tm.has_model(True))

# ======================================================================
print('\n[G11] 好图召回下限 → 压低「坏图判好」')
# 用重叠更大的数据：类别太容易分开时概率两极分化，两个下限会选中同一阈值
feats_h, labels_h = make_synthetic(250, 250, seed=7, shift=0.9)
ev_by_floor = {}
for floor in (0.9, 0.5):
    Config.BINARY_MIN_GOOD_RECALL = floor
    tm_f = TrainingManager()
    ok_f, msg_f = tm_f.train(feats_h, labels_h, verbose=0, architecture='light',
                             binary=True)
    check(f'G11a floor={floor} 训练成功', ok_f, msg_f[:100])
    ev_f = tm_f.classifier.last_eval
    ev_by_floor[floor] = ev_f
    recall_f = ev_f['report']['好图片']['recall']
    check(f'G11b floor={floor} 好图召回不低于下限',
          recall_f >= floor - 1e-6, f'{recall_f:.4f} < {floor}')
    check(f'G11c floor={floor} 评估里记录了下限',
          abs((ev_f.get('min_good_recall') or 0) - floor) < 1e-9,
          str(ev_f.get('min_good_recall')))

def _bad_as_good(ev_f):
    cm_f, labs_f = ev_f['confusion_matrix'], ev_f['cm_labels']
    return cm_f[labs_f.index('坏图片')][labs_f.index('好图片')]

check('G11d 下限更低时阈值更高（更保守）',
      ev_by_floor[0.5]['decision_threshold'] > ev_by_floor[0.9]['decision_threshold'],
      f"{ev_by_floor[0.5]['decision_threshold']} vs "
      f"{ev_by_floor[0.9]['decision_threshold']}")
check('G11e 下限更低时坏图判好更少',
      _bad_as_good(ev_by_floor[0.5]) <= _bad_as_good(ev_by_floor[0.9]),
      f"{_bad_as_good(ev_by_floor[0.5])} vs {_bad_as_good(ev_by_floor[0.9])}")

Config.BINARY_MIN_GOOD_RECALL = 0.74  # 恢复默认

# ======================================================================
print('\n[G12] 特征裁剪与 bagging')
check('G12a 评估记录特征维度上限',
      ev.get('feature_limit') == Config.BINARY_FEATURE_LIMIT,
      str(ev.get('feature_limit')))
check('G12b 训练了 3 个 bagging 成员',
      len(tm.classifier.models) == Config.BINARY_GBDT_BAG,
      str(len(tm.classifier.models)))
check('G12c 每个成员的输入维度已裁剪',
      all(getattr(m, 'n_features_in_', 0) <= Config.BINARY_FEATURE_LIMIT
          for m in tm.classifier.models),
      str([getattr(m, 'n_features_in_', 0) for m in tm.classifier.models]))
tm_r = TrainingManager()
check('G12d 重新加载成功', tm_r.load_model(True))
check('G12e 加载后仍是 3 个成员且维度一致',
      len(tm_r.classifier.models) == Config.BINARY_GBDT_BAG
      and tm_r.classifier.feature_limit == Config.BINARY_FEATURE_LIMIT,
      f'{len(tm_r.classifier.models)} / {tm_r.classifier.feature_limit}')
check('G12f 307 维输入仍可直接预测（内部自动裁剪）',
      tm_r.predict(np.zeros(307, dtype=np.float32))[0] in ('好图片', '坏图片'))

# ======================================================================
print('\n' + '=' * 60)
print(f'PASS {len(PASS)} / {len(PASS) + len(FAIL)}')
if FAIL:
    print('FAILED:')
    for item in FAIL:
        print('  -', item)
    sys.exit(1)
print('ALL GREEN')
