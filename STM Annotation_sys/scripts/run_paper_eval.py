# -*- coding: utf-8 -*-
"""论文评估协议：独立测试集 + 多折多种子重复 + 时间外推划分。

用法（在项目根目录）:
  "python" scripts/run_paper_eval.py --backend gbdt
  "python" scripts/run_paper_eval.py --backend cnn \
      --archs resnet18,resnet50,efficientnet_b0,swin_t --folds 5
  "python" scripts/run_paper_eval.py --backend gbdt --time-split

协议说明（对应 paper/evaluation_protocol.md）:
  - 重复划分 holdout: 每次按 15% 分层隔离测试集（模型/早停/阈值校准全程
    不可见），GBDT 每折内部 3 种子 bagging（Config.BINARY_GBDT_BAG），
    折间种子不同 → 报告测试集指标 mean±std；
  - CNN: 每架构 × N 折，划分种子同时固定 torch 初始化（可复现）；
  - 时间外推 (--time-split): 2021 年数据训练（内部 20% 验证校准阈值），
    2023 年数据整体作测试集，不参与任何选择。

产出: data/reports/paper_eval/paper_eval_<ts>.json + paper_eval_latest.json
      + 终端 mean±std 汇总表。
"""
import argparse
import json
import os
import sys
import time
from collections import OrderedDict

import numpy as np

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BASE)
os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')

from config import Config
from core.annotation_manager import AnnotationManager
from models.binary_classifier import BinaryFeatureClassifier
from models.stm_classifier import STMClassifierCNN
from sklearn.metrics import balanced_accuracy_score, roc_auc_score

TEST_FRAC = 0.15
FOLD_SEEDS = [101, 202, 303, 404, 505]


def summarize_test(eval_dict):
    t = (eval_dict or {}).get('test')
    if not t:
        return None
    row = {
        'accuracy': t['accuracy'],
        'balanced_accuracy': t['balanced_accuracy'],
        'auc': t.get('auc'),
        'good_recall': t.get('good_recall'),
        'bad_as_good': t.get('bad_as_good'),
        'n_test': t['n_test'],
        'split_seed': t.get('split_seed'),
    }
    return row


def mean_std(rows, key):
    vals = [r[key] for r in rows if r.get(key) is not None]
    if not vals:
        return None
    return {'mean': float(np.mean(vals)), 'std': float(np.std(vals)),
            'n': len(vals)}


def aggregate(rows):
    return {k: mean_std(rows, k) for k in
            ('accuracy', 'balanced_accuracy', 'auc', 'good_recall',
             'bad_as_good')}


def fmt_stat(stat, pct=False):
    if stat is None:
        return 'n/a'
    v = stat['mean']
    s = stat['std']
    text = f'{v:.2%} ± {s:.2%}' if pct else f'{v:.3f} ± {s:.3f}'
    return f'{text} (n={stat["n"]})'


def run_gbdt(features, labels, folds):
    print(f'\n===== GBDT: {folds} 次重复划分 × '
          f'{max(1, int(getattr(Config, "BINARY_GBDT_BAG", 3) or 1))} 种子 bagging =====')
    rows = []
    for index, seed in enumerate(FOLD_SEEDS[:folds], start=1):
        clf = BinaryFeatureClassifier(random_state=seed)
        t0 = time.time()
        ok, msg = clf.train(features, labels, verbose=0, test_frac=TEST_FRAC)
        if not ok:
            print(f'[fold {index}] 训练失败: {msg[:120]}')
            continue
        row = summarize_test(clf.last_eval)
        row['fold'] = index
        row['val_balanced_acc'] = clf.last_eval.get('best_balanced_acc')
        row['threshold'] = clf.last_eval.get('decision_threshold')
        rows.append(row)
        print(f'[fold {index}] test acc={row["accuracy"]:.2%} '
              f'bal={row["balanced_accuracy"]:.2%} '
              f'auc={row["auc"]:.3f} good_recall={row["good_recall"]:.2%} '
              f'bad->good={row["bad_as_good"]} ({time.time() - t0:.1f}s)')
    return rows


def build_cnn(architecture, n_samples):
    if architecture == 'resnet50':
        lr = Config.RESNET_LEARNING_RATE
        wd = Config.RESNET_WEIGHT_DECAY
    else:
        preset = Config.architecture_preset(architecture)
        lr = preset['lr']
        wd = preset['weight_decay']
    input_size = (Config.RESNET_INPUT_SIZE // 2) if n_samples < 100 \
        else Config.RESNET_INPUT_SIZE
    return STMClassifierCNN(
        input_size=input_size,
        batch_size=min(32, max(8, n_samples // 10)),
        epochs=Config.MODEL_EPOCHS,
        architecture=architecture,
        freeze_backbone=Config.RESNET_FREEZE_BACKBONE,
        learning_rate=lr,
        weight_decay=wd,
        class_weighted_loss=Config.CLASS_WEIGHTED_LOSS,
    )


def run_cnn(features, labels, architectures, folds):
    results = OrderedDict()
    n = len(features)
    for arch in architectures:
        print(f'\n===== CNN {arch}: {folds} 次重复划分 =====')
        rows = []
        for index, seed in enumerate(FOLD_SEEDS[:folds], start=1):
            clf = build_cnn(arch, n)
            t0 = time.time()
            ok, msg = clf.train_with_gpu_fallback(
                features, labels, verbose=0,
                test_frac=TEST_FRAC, split_seed=seed)
            if not ok:
                print(f'[{arch} fold {index}] 训练失败: {msg[:160]}')
                continue
            row = summarize_test(clf.last_eval)
            if row is None:
                print(f'[{arch} fold {index}] 无测试集评估结果（意外）')
                continue
            row['fold'] = index
            rows.append(row)
            print(f'[{arch} fold {index}] test acc={row["accuracy"]:.2%} '
                  f'bal={row["balanced_accuracy"]:.2%} '
                  f'auc={row["auc"]:.3f} '
                  f'good_recall={row["good_recall"]:.2%} '
                  f'({time.time() - t0:.0f}s)')
        results[arch] = rows
    return results


def run_time_split(features, labels, names):
    """2021 训练 → 2023 测试（GBDT）。阈值在 2021 内部验证集校准。"""
    years = []
    for name in names:
        stem = os.path.splitext(str(name))[0]
        years.append(stem[:4] if stem[:4].isdigit() else 'unknown')
    years = np.array(years)
    mask_train = years == '2021'
    mask_test = years == '2023'
    print(f'\n===== 时间外推: 2021 训练 {int(mask_train.sum())} 张 → '
          f'2023 测试 {int(mask_test.sum())} 张 =====')
    if mask_train.sum() < 30 or mask_test.sum() < 30:
        print('某一年样本过少，时间外推实验不可行')
        return None

    feats_train = [f for f, m in zip(features, mask_train) if m]
    labels_train = [l for l, m in zip(labels, mask_train) if m]
    feats_test = [f for f, m in zip(features, mask_test) if m]
    labels_test = [l for l, m in zip(labels, mask_test) if m]

    clf = BinaryFeatureClassifier(random_state=42)
    ok, msg = clf.train(feats_train, labels_train, verbose=0)
    if not ok:
        print(f'2021 训练失败: {msg[:120]}')
        return None

    X_all = np.array(feats_test, dtype=np.float64)
    limit = int(clf.feature_limit or 0)
    if 0 < limit < X_all.shape[1]:
        X_all = X_all[:, :limit]
    probs = np.mean([m.predict_proba(X_all) for m in clf.models], axis=0)
    good_idx = clf.class_names.index('好图片')
    p_good = probs[:, good_idx]
    preds = np.where(p_good >= clf.decision_threshold, good_idx,
                     1 - good_idx)
    le = clf.label_encoder
    y_true = le.transform(labels_test)
    good_true = y_true == good_idx
    result = {
        'n_train_2021': int(mask_train.sum()),
        'n_test_2023': int(mask_test.sum()),
        'accuracy': float(np.mean(preds == y_true)),
        'balanced_accuracy': float(balanced_accuracy_score(y_true, preds)),
        'auc': float(roc_auc_score(good_true.astype(int), p_good)),
        'good_recall': (float(np.mean(preds[good_true] == good_idx))
                        if good_true.any() else None),
        'bad_as_good': int(np.sum((preds == good_idx) & ~good_true)),
        'threshold': clf.decision_threshold,
        'label_counts_2023': {str(name): int(c) for name, c in
                              zip(*np.unique(labels_test,
                                             return_counts=True))},
    }
    print(f"时间外推: acc={result['accuracy']:.2%} "
          f"bal={result['balanced_accuracy']:.2%} "
          f"AUC={result['auc']:.3f} "
          f"good_recall={result['good_recall']:.2%} "
          f"bad->good={result['bad_as_good']}")
    return result


def write_outputs(out_dir, payload):
    os.makedirs(out_dir, exist_ok=True)
    stamp = time.strftime('%Y%m%d_%H%M%S')
    path_full = os.path.join(out_dir, f'paper_eval_{stamp}.json')
    path_latest = os.path.join(out_dir, 'paper_eval_latest.json')
    for path in (path_full, path_latest):
        with open(path, 'w', encoding='utf-8') as handle:
            json.dump(payload, handle, ensure_ascii=False, indent=1)
    print(f'\n结果已写入: {path_full}')
    return path_latest


def print_summary(payload):
    print('\n========== 论文评估汇总（独立测试集口径） ==========')
    if payload.get('gbdt_rows'):
        agg = aggregate(payload['gbdt_rows'])
        print(f"GBDT  acc={fmt_stat(agg['accuracy'], True)}  "
              f"bal={fmt_stat(agg['balanced_accuracy'], True)}  "
              f"AUC={fmt_stat(agg['auc'])}  "
              f"good_recall={fmt_stat(agg['good_recall'], True)}  "
              f"bad->good={fmt_stat(agg['bad_as_good'])}")
    for arch, rows in (payload.get('cnn') or {}).items():
        if not rows:
            continue
        agg = aggregate(rows)
        print(f"{arch}  acc={fmt_stat(agg['accuracy'], True)}  "
              f"bal={fmt_stat(agg['balanced_accuracy'], True)}  "
              f"AUC={fmt_stat(agg['auc'])}  "
              f"good_recall={fmt_stat(agg['good_recall'], True)}  "
              f"bad->good={fmt_stat(agg['bad_as_good'])}")
    if payload.get('time_split'):
        ts = payload['time_split']
        print(f"时间外推(2021→2023)  acc={ts['accuracy']:.2%}  "
              f"bal={ts['balanced_accuracy']:.2%}  AUC={ts['auc']:.3f}  "
              f"good_recall={ts['good_recall']:.2%}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--backend', choices=['gbdt', 'cnn', 'all'],
                        default='gbdt')
    parser.add_argument('--archs', default='resnet18,resnet50,'
                        'efficientnet_b0,swin_t')
    parser.add_argument('--folds', type=int, default=5)
    parser.add_argument('--time-split', action='store_true',
                        help='附加 2021→2023 时间外推实验（GBDT）')
    args = parser.parse_args()

    print('加载训练数据（二元口径，带文件名）…')
    manager = AnnotationManager()
    features, labels, names = manager.get_training_data(
        binary=True, return_names=True)
    print(f'样本总数: {len(features)}（好图 '
          f'{sum(1 for l in labels if l == "好图片")}）')
    if len(features) < 100:
        print('样本过少，终止')
        return 1

    payload = {
        'protocol': {
            'test_frac': TEST_FRAC,
            'fold_seeds': FOLD_SEEDS[:args.folds],
            'gbdt_bag': int(getattr(Config, 'BINARY_GBDT_BAG', 3) or 1),
            'feature_limit': int(getattr(Config, 'BINARY_FEATURE_LIMIT',
                                         0) or 0),
            'min_good_recall': float(
                getattr(Config, 'BINARY_MIN_GOOD_RECALL', 0) or 0),
            'good_miss_cost': float(
                getattr(Config, 'BINARY_GOOD_IMAGE_PENALTY', 1) or 1),
            'bad_as_good_cost': float(
                getattr(Config, 'BINARY_BAD_AS_GOOD_PENALTY', 1) or 1),
        },
        'n_samples': len(features),
    }

    if args.backend in ('gbdt', 'all'):
        payload['gbdt_rows'] = run_gbdt(features, labels, args.folds)
    if args.backend in ('cnn', 'all'):
        archs = [a.strip() for a in args.archs.split(',') if a.strip()]
        payload['cnn'] = run_cnn(features, labels, archs, args.folds)
    if args.time_split:
        payload['time_split'] = run_time_split(features, labels, names)

    out_dir = os.path.join(Config.REPORT_DIR, 'paper_eval')
    write_outputs(out_dir, payload)
    print_summary(payload)
    return 0


if __name__ == '__main__':
    sys.exit(main())
