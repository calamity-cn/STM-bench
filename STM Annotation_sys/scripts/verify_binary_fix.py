# -*- coding: utf-8 -*-
"""真实数据验证：二元分类修复后好图召回是否真的提起来。

不覆盖用户模型文件（MODEL_DIR/REPORT_DIR 重定向到临时目录）。
用 light 架构跑（与 ResNet-50 共用同一套选模型/阈值逻辑，只为快速验证）。

用法:
  "python" scripts/verify_binary_fix.py
"""
import json
import os
import sys
import tempfile

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BASE)

SBX = tempfile.mkdtemp(prefix='_verify_binary_')

from config import Config

Config.MODEL_DIR = SBX
Config.MODEL_PATH = os.path.join(SBX, 'stm_classifier')
Config.REPORT_DIR = os.path.join(SBX, 'reports')

from core.annotation_manager import AnnotationManager
from core.training_manager import TrainingManager

print('读取真实训练数据（二元口径）…')
features, labels = AnnotationManager().get_training_data(binary=True)
print(f'样本 {len(features)}，' +
      f'好图 {labels.count("好图片")}，坏图 {labels.count("坏图片")}')

tm = TrainingManager()
ok, message = tm.train(features, labels, verbose=1,
                       architecture='light', binary=True)
print('训练结果:', ok)
if not ok:
    print(message)
    sys.exit(1)

ev = tm.classifier.last_eval
print('-' * 60)
print(f"最佳验证准确率: {ev['best_val_acc']:.2%}")
print(f"最佳平衡准确率: {ev['best_balanced_acc']:.2%}（随机/全判多数类 = 50%）")
print(f"最终平衡准确率: {ev['balanced_accuracy']:.2%}")
print(f"判定阈值: p(好图) >= {ev['decision_threshold']:.3f}"
      f"（好图误判代价 ×{ev['good_miss_cost']:g}）")
print(f"最佳 epoch: {ev['best_epoch']} / 共 {ev['epochs_run']} 轮")
print('分类报告:')
for name, row in ev['report'].items():
    if isinstance(row, dict):
        print(f"  {name:<8} precision={row['precision']:.3f} "
              f"recall={row['recall']:.3f} f1={row['f1-score']:.3f} "
              f"support={int(row['support'])}")
    else:
        print(f"  accuracy={row:.4f}")
print('混淆矩阵（行=真实，列=预测）:', ev['cm_labels'], ev['confusion_matrix'])
print('-' * 60)
good = ev['report'].get('好图片', {})
baseline = 0.0
print(f"好图召回: {good.get('recall', 0):.2%}（修复前为 0%，全判坏图基线）")
print(f'沙盒: {SBX}')
with open(os.path.join(SBX, 'summary.json'), 'w', encoding='utf-8') as handle:
    json.dump(ev, handle, ensure_ascii=False, indent=1)
