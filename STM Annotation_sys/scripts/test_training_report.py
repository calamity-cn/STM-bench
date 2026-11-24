# -*- coding: utf-8 -*-
"""训练报告（utils/training_report.py）回归测试。

用法:
  QT_QPA_PLATFORM=offscreen "python" ^
      scripts/test_training_report.py

覆盖:
  T1  tm.train 成功后自动生成报告 + training_stats['report_path'] + latest 拷贝
  T2  报告内容：概览 / 类别分布 / 曲线 SVG / 分类报告 / 混淆矩阵 / 备注
  T3  二元口径：报告标注「二元分类」，类别分布只剩 好/坏
  T4  混合分类器（样本 < 30）：无曲线/无混淆矩阵时不崩，报告仍生成
  T5  report_path 上的文件可读、UTF-8、含结束标签（完整性）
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

SBX = tempfile.mkdtemp(prefix='_treport_')
REPORT_DIR = os.path.join(SBX, 'reports')

from config import Config

Config.REPORT_DIR = REPORT_DIR
Config.MODEL_DIR = SBX
Config.MODEL_PATH = os.path.join(SBX, 'stm_classifier')

from core.training_manager import TrainingManager


def make_synthetic(n_per_class=30, dim=307, classes=('好图片', '图像模糊', '漂移')):
    rng = np.random.default_rng(0)
    feats, labels = [], []
    for idx, name in enumerate(classes):
        block = rng.normal(size=(n_per_class, dim)).astype('float32')
        block[:, idx % dim] += 2.0
        feats.extend(block.tolist())
        labels.extend([name] * n_per_class)
    return feats, labels


# ======================================================================
print('\n[T1/T2] 多分类训练 → 报告生成 + 内容')
feats, labels = make_synthetic()
tm = TrainingManager()
ok, msg = tm.train(feats, labels, verbose=0, architecture='light')
check('T1a 多分类训练成功', ok, msg[:120])

report_path = tm.training_stats.get('report_path')
check('T1b training_stats 记录 report_path', bool(report_path), str(tm.training_stats))
check('T1c 报告文件存在', report_path and os.path.exists(report_path), str(report_path))
check('T1d 报告在指定 REPORT_DIR',
      report_path and os.path.dirname(os.path.abspath(report_path))
      == os.path.abspath(REPORT_DIR), str(report_path))
check('T1e 训练完成消息含报告路径', '训练报告已保存' in msg, msg[-120:])

latest = os.path.join(REPORT_DIR, 'training_report_latest.html')
check('T1f latest 拷贝存在', os.path.exists(latest))

json_latest = os.path.join(REPORT_DIR, 'training_result_latest.json')
check('T1g 结构化 JSON sidecar 存在', os.path.exists(json_latest))
json_data = {}
if os.path.exists(json_latest):
    with open(json_latest, encoding='utf-8') as handle:
        json_data = json.load(handle)
check('T1h JSON 含混淆矩阵与分类报告',
      bool(json_data.get('eval', {}).get('confusion_matrix'))
      and bool(json_data.get('eval', {}).get('report')),
      str(list(json_data.get('eval', {}).keys())))

html = ''
if report_path and os.path.exists(report_path):
    with open(report_path, encoding='utf-8') as handle:
        html = handle.read()
check('T2a 标题存在', 'STM 分类模型训练报告' in html)
check('T2b 概览：架构名', 'light' in html or '轻量级' in html, html[:200])
check('T2c 概览：最佳验证准确率', '最佳验证准确率' in html)
check('T2d 类别分布含三个类别',
      all(name in html for name in ('好图片', '图像模糊', '漂移')))
check('T2e 曲线 SVG（两条图、四个序列）',
      html.count('<svg') == 2 and '验证损失' in html and '训练准确率' in html,
      str(html.count('<svg')))
check('T2f 分类报告表', 'precision' in html and 'recall' in html and 'f1-score' in html)
check('T2g 混淆矩阵', '混淆矩阵' in html)
check('T2h 备注含早停或类别加权', ('早停' in html) or ('类别加权' in html))
check('T2i HTML 完整闭合', html.rstrip().endswith('</html>'))

# ======================================================================
print('\n[T3] 二元口径报告')
feats_b, labels_b = make_synthetic(classes=('好图片', '坏图片'))
tm_b = TrainingManager()
ok_b, msg_b = tm_b.train(feats_b, labels_b, verbose=0, architecture='light',
                         binary=True)
check('T3a 二元训练成功', ok_b, msg_b[:120])
path_b = tm_b.training_stats.get('report_path')
html_b = ''
if path_b and os.path.exists(path_b):
    with open(path_b, encoding='utf-8') as handle:
        html_b = handle.read()
check('T3b 报告标注二元分类', '二元分类（好图 / 坏图）' in html_b, html_b[:300])
check('T3c 备注含二元口径说明', '合并为单一「坏图片」' in html_b)

# ======================================================================
print('\n[T4] 混合分类器（无历史/无混淆矩阵）降级路径')
# TrainingManager.train 入口有 MIN_TRAINING_SAMPLES=50 门槛，混合分类器
# 只在历史数据/低层调用中出现——这里直接训练 HybridClassifier 再生成报告。
from models.hybrid_classifier import HybridClassifier
from utils.training_report import generate_training_report

feats_h, labels_h = make_synthetic(n_per_class=6, classes=('好图片', '图像模糊'))
hyb = HybridClassifier(use_pca=True)
ok_h, msg_h = hyb.train(feats_h, labels_h, cv_folds=2)
check('T4a 混合分类器训练成功', ok_h, msg_h[:120])
stats_h = {'n_samples': len(feats_h), 'n_features': 307,
           'architecture': 'hybrid', 'binary': False, 'model_type': 'Hybrid'}
path_h = generate_training_report(hyb, stats_h)
check('T4b 报告仍生成', path_h and os.path.exists(path_h), str(path_h))
html_h = ''
if path_h and os.path.exists(path_h):
    with open(path_h, encoding='utf-8') as handle:
        html_h = handle.read()
check('T4c 无曲线时 SVG 缺省', html_h.count('<svg') == 0, str(html_h.count('<svg')))
check('T4d 无混淆矩阵节', '混淆矩阵' not in html_h)
check('T4e 概览仍显示样本数', str(len(feats_h)) in html_h)

# ======================================================================
print('\n[T5] latest 拷贝指向最近一次（混合）报告')
with open(latest, encoding='utf-8') as handle:
    latest_html = handle.read()
check('T5a latest 内容为最近一次报告', '二元分类（好图 / 坏图）' not in latest_html
      and str(len(feats_h)) in latest_html)

# ======================================================================
print('\n' + '=' * 60)
print(f'PASS {len(PASS)} / {len(PASS) + len(FAIL)}')
if FAIL:
    print('FAILED:')
    for item in FAIL:
        print('  -', item)
    sys.exit(1)
print('ALL GREEN')
