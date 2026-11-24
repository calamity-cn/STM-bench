# -*- coding: utf-8 -*-
"""诊断：二元好/坏分类到底能做到多好？

同一份真实数据、同一划分，对比：
  1) 逻辑回归（线性基线）
  2) 梯度提升树（非线性基线）
  3) 随机森林
看 AUC / 好图召回。若简单模型也上不去 → 特征或标签的可分性到顶了；
若明显高于 CNN → 是 CNN 管线的问题，应考虑换模型。

用法:
  "python" scripts/diag_binary_baselines.py
"""
import os
import sys

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BASE)

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, balanced_accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from core.annotation_manager import AnnotationManager

features, labels = AnnotationManager().get_training_data(binary=True)
X = np.array(features, dtype=np.float64)
y = np.array([1 if label == '好图片' else 0 for label in labels])

X_train, X_val, y_train, y_val = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y)
print(f'训练 {len(y_train)}（好图 {int(y_train.sum())}），'
      f'验证 {len(y_val)}（好图 {int(y_val.sum())}）')
print('-' * 66)

models = {
    '逻辑回归 (balanced)': make_pipeline(
        StandardScaler(),
        LogisticRegression(max_iter=2000, class_weight='balanced', C=0.1)),
    '梯度提升树': HistGradientBoostingClassifier(
        max_iter=300, learning_rate=0.06, max_leaf_nodes=15,
        class_weight='balanced', random_state=42),
    '随机森林': RandomForestClassifier(
        n_estimators=300, min_samples_leaf=5, class_weight='balanced_subsample',
        n_jobs=-1, random_state=42),
}

for name, model in models.items():
    model.fit(X_train, y_train)
    prob = model.predict_proba(X_val)[:, 1]
    auc = roc_auc_score(y_val, prob)
    best_balanced, best_t, best_recall = 0, 0.5, 0
    for t in np.arange(0.05, 0.96, 0.01):
        pred = (prob >= t).astype(int)
        balanced = balanced_accuracy_score(y_val, pred)
        recall_good = float(np.mean(pred[y_val == 1] == 1))
        if balanced > best_balanced:
            best_balanced, best_t = balanced, t
            best_recall = recall_good
    print(f'{name:<20} AUC={auc:.3f}  最佳平衡准确={best_balanced:.1%}'
          f'（阈值 {best_t:.2f}，好图召回 {best_recall:.1%}）')
