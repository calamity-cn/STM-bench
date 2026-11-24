# -*- coding: utf-8 -*-
"""诊断二元模型的区分能力与代价敏感阈值曲线。

加载指定沙盒里训练好的模型，重建同一验证集（同一 random_state/分层），
计算 ROC-AUC，并给出不同"好图漏检代价"下的阈值、召回、精确率。

用法:
  python scripts/diag_binary_scores.py ^
      <temp>/_verify_binary_xxx
"""
import os
import sys

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BASE)

import numpy as np
import torch
from sklearn.metrics import roc_auc_score, balanced_accuracy_score
from sklearn.model_selection import train_test_split

from config import Config

sandbox = sys.argv[1] if len(sys.argv) > 1 else ''
Config.MODEL_DIR = sandbox or Config.MODEL_DIR
Config.MODEL_PATH = os.path.join(Config.MODEL_DIR, 'stm_classifier')

from core.annotation_manager import AnnotationManager
from models.stm_classifier import STMClassifierCNN

features_list, labels_list = AnnotationManager().get_training_data(binary=True)
X = np.array(features_list, dtype=np.float32)

clf = STMClassifierCNN()
prefix = Config.model_path_for_mode(True)
if not clf.load_model(prefix):
    raise SystemExit(f'加载模型失败: {prefix}')

y = clf.label_encoder.transform(labels_list)
X_images = clf._preprocess_features(X)
_, X_val, _, y_val = train_test_split(
    X_images, y, test_size=clf.validation_split, random_state=42, stratify=y)
X_val = (X_val - clf.mean) / clf.std

clf.model.eval()
with torch.no_grad():
    logits = clf.model(torch.from_numpy(X_val).float().to(clf.device))
    probs = torch.softmax(logits, 1).cpu().numpy()
classes = list(clf.class_names)
good_i = classes.index('好图片')
p_good = probs[:, good_i]
is_good = (y_val == good_i)

auc = roc_auc_score(is_good.astype(int), p_good)
print(f'验证集: {len(y_val)}（好图 {int(is_good.sum())}，坏图 {int((~is_good).sum())}）')
print(f'ROC-AUC: {auc:.4f}（0.5 = 无区分能力）')
print(f'p(好图) 分布: 好图均值 {p_good[is_good].mean():.3f} / '
      f'坏图均值 {p_good[~is_good].mean():.3f}')
print('-' * 74)
print(f'{"代价":>6} {"阈值":>6} {"好图召回":>9} {"坏图召回":>9} '
      f'{"好图精确":>9} {"平衡准确":>9}')
for penalty in (1, 2, 4, 8, 16, 30, 60):
    best = None
    for t in np.arange(0.01, 1.0, 0.005):
        pred_good = p_good >= t
        missed = int(np.sum(~pred_good & is_good))
        wrong = int(np.sum(pred_good & ~is_good))
        cost = penalty * missed + wrong
        if best is None or cost < best[0]:
            best = (cost, float(t), missed, wrong)
    _, t, missed, wrong = best
    rec_good = 1 - missed / max(int(is_good.sum()), 1)
    rec_bad = 1 - wrong / max(int((~is_good).sum()), 1)
    precision_good = (int(is_good.sum()) - missed) / max(
        int(is_good.sum()) - missed + wrong, 1)
    balanced = balanced_accuracy_score(
        is_good.astype(int), (p_good >= t).astype(int))
    print(f'{penalty:>6} {t:>6.3f} {rec_good:>9.1%} {rec_bad:>9.1%} '
          f'{precision_good:>9.1%} {balanced:>9.1%}')
