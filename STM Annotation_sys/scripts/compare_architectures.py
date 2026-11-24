# scripts/compare_architectures.py
"""在同一数据划分上横向对比四种主干网络的学习能力。

软件内置 ResNet-50，另加 EfficientNet-B0 / ConvNeXt-Tiny / Swin-Tiny
（见 models/architectures.py 与界面上的"模型架构"下拉框）。本脚本把这四种
架构放在**完全相同的训练/测试划分**上各训练一次，输出可直接引用的对比表。

用法示例：
    python scripts/compare_architectures.py                      # 四种全跑
    python scripts/compare_architectures.py --archs resnet50 swin_t
    python scripts/compare_architectures.py --epochs 30 --tag quick
    python scripts/compare_architectures.py --max-samples 600     # 快速试跑
    python scripts/compare_architectures.py --folds 5 --tag cv5   # 5 折交叉验证

输出（默认 data/reports）：
    architecture_comparison_<tag>.json   完整指标 + 训练曲线
    architecture_comparison_<tag>.csv    一行一个模型，方便丢进 Excel
    architecture_comparison_<tag>.md     Markdown 对比表

口径说明：
  * 默认（--folds 1）外层先按 8:2 分层切出 test（固定种子），test 全程
    不参与训练与选模型；
  * --folds K（K≥2）改为 K 折分层交叉验证：每折都重新训练一个模型，
    每个样本恰好被预测一次，最后把**所有折的预测汇总**算指标（等价于
    cross_val_predict），同时给出各折的均值±标准差——小数据集上比单次
    划分稳得多，不会因为一次运气好的划分就高估某个架构；
  * 每个架构内部再由 STMClassifierCNN 从训练部分切 20% 做验证/早停；
  * 四种架构共用同一批数据与同一套折划分，差异只来自网络本身。
"""
import argparse
import csv
import json
import math
import os
import random
import sys
import time
from collections import Counter

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

import numpy as np
import torch
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

from config import Config
from core.annotation_manager import AnnotationManager
from models.architectures import count_parameters
from models.stm_classifier import STMClassifierCNN


def parse_args():
    parser = argparse.ArgumentParser(description='横向对比多种主干网络')
    parser.add_argument('--archs', nargs='+', default=Config.available_architecture_keys(),
                        choices=Config.available_architecture_keys(),
                        help='要对比的架构，默认全部四种')
    parser.add_argument('--epochs', type=int, default=Config.MODEL_EPOCHS)
    parser.add_argument('--input-size', type=int, default=Config.RESNET_INPUT_SIZE)
    parser.add_argument('--batch-size', type=int, default=16)
    parser.add_argument('--test-size', type=float, default=0.2)
    parser.add_argument('--validation-split', type=float, default=0.2)
    parser.add_argument('--max-samples', type=int, default=None,
                        help='只取这么多张做快速试跑（分层抽样，默认全部）')
    parser.add_argument('--folds', type=int, default=1,
                        help='K 折分层交叉验证（≥2 时启用；默认 1 = 单次 8:2 划分）。'
                             '耗时约等于 K 倍，但指标更稳。')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--tag', default='all')
    parser.add_argument('--out-dir', default=None)
    return parser.parse_args()


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def wilson_interval(successes: int, total: int, z: float = 1.96):
    """准确率的 Wilson 95% 置信区间。"""
    if total == 0:
        return 0.0, 0.0
    proportion = successes / total
    denominator = 1 + z ** 2 / total
    centre = (proportion + z ** 2 / (2 * total)) / denominator
    half = z * math.sqrt(
        proportion * (1 - proportion) / total + z ** 2 / (4 * total ** 2)
    ) / denominator
    return centre - half, centre + half


def metrics_from_predictions(truths, predictions, confidences=None):
    """由一组真实标签/预测标签算指标（单折与多折汇总共用同一口径）。"""
    truths = list(truths)
    predictions = list(predictions)
    confidences = list(confidences or [])

    correct = int(sum(1 for t, p in zip(truths, predictions) if t == p))
    ci_low, ci_high = wilson_interval(correct, len(truths))
    labels_present = sorted(set(truths) | set(predictions))

    return {
        'n_samples': len(truths),
        'accuracy': float(accuracy_score(truths, predictions)),
        'accuracy_ci95': [float(ci_low), float(ci_high)],
        'balanced_accuracy': float(balanced_accuracy_score(truths, predictions)),
        'macro_f1': float(f1_score(truths, predictions, average='macro', zero_division=0)),
        'weighted_f1': float(f1_score(truths, predictions, average='weighted', zero_division=0)),
        'mean_confidence': float(np.mean(confidences)) if confidences else 0.0,
        'labels': labels_present,
        'confusion_matrix': confusion_matrix(truths, predictions, labels=labels_present).tolist(),
        'support': {name: int(sum(1 for t in truths if t == name)) for name in labels_present},
    }


def evaluate_on_test(classifier, features, labels, test_indices,
                     keep_predictions: bool = False):
    """在留出的测试集上评估，返回指标字典。

    keep_predictions=True 时把真实/预测标签一并放进字典（多折汇总要用），
    汇总前会移除，不会写进最终报告。
    """
    subset = [features[i] for i in test_indices]
    truths = [labels[i] for i in test_indices]
    results = classifier.predict_batch(subset)
    predictions = [pred for pred, _ in results]
    confidences = [conf for _, conf in results]
    metrics = metrics_from_predictions(truths, predictions, confidences)
    if keep_predictions:
        metrics['truths'] = truths
        metrics['predictions'] = predictions
    return metrics


def run_one(architecture, features, labels, train_indices, test_indices, args,
            fold: int = 0, n_folds: int = 1):
    """训练单个架构（单折）并返回结果字典。"""
    preset = Config.architecture_preset(architecture)
    set_seed(args.seed + fold)

    classifier = STMClassifierCNN(
        input_size=args.input_size,
        batch_size=args.batch_size,
        epochs=args.epochs,
        architecture=architecture,
        learning_rate=preset['lr'],
        weight_decay=preset['weight_decay'],
        validation_split=args.validation_split,
    )

    train_features = [features[i] for i in train_indices]
    train_labels = [labels[i] for i in train_indices]

    print('-' * 78)
    fold_note = f' [折 {fold + 1}/{n_folds}]' if n_folds > 1 else ''
    print(f'>>> {Config.architecture_display_name(architecture)}{fold_note}  '
          f'(lr={preset["lr"]:g}, wd={preset["weight_decay"]:g}, '
          f'输入 {args.input_size}px, {args.epochs} epochs)')

    started = time.time()
    success, message = classifier.train(train_features, train_labels, verbose=1)
    elapsed = time.time() - started
    if not success:
        print('    训练失败:', message)
        return {'architecture': architecture, 'ok': False, 'error': message,
                'fold': fold}

    history = classifier.training_history or {}
    best_val_acc = float(max(history.get('val_accuracy', [0]) or [0]))
    metrics = evaluate_on_test(
        classifier, features, labels, test_indices, keep_predictions=n_folds > 1
    )

    result = {
        'architecture': architecture,
        'display_name': Config.architecture_display_name(architecture),
        'fold': fold,
        'ok': True,
        'params_total': int(sum(p.numel() for p in classifier.model.parameters())),
        'params_trainable': int(count_parameters(classifier.model)),
        'train_seconds': float(elapsed),
        'epochs_run': len(history.get('accuracy', [])),
        'best_val_accuracy': best_val_acc,
        'final_train_accuracy': float((history.get('accuracy') or [0])[-1]),
        'history': history,
        'test_metrics': metrics,
    }

    print(f'    test acc {metrics["accuracy"]:.2%}  macro-F1 {metrics["macro_f1"]:.4f}  '
          f'balanced acc {metrics["balanced_accuracy"]:.2%}  '
          f'({elapsed:.0f}s, {result["epochs_run"]} epochs)')
    return result


def aggregate_folds(architecture, fold_results, n_folds):
    """把 K 折结果汇总成一个架构级结果。

    * 汇总指标：把各折的 (真实标签, 预测标签) 拼起来统一计算——每个样本
      恰好被预测一次，等价于 sklearn 的 cross_val_predict，不会重复计数；
    * 稳定性：另给各折准确率 / Macro-F1 的均值与标准差。
    """
    ok_folds = [r for r in fold_results if r.get('ok')]
    if not ok_folds:
        return {'architecture': architecture, 'ok': False,
                'error': fold_results[0].get('error', '全部折训练失败')}

    truths, predictions = [], []
    for item in ok_folds:
        metrics = item['test_metrics']
        truths.extend(metrics.get('truths', []))
        predictions.extend(metrics.get('predictions', []))
        # 汇总用完之后移除，避免 JSON 里出现上万条标签
        metrics.pop('truths', None)
        metrics.pop('predictions', None)

    pooled = metrics_from_predictions(truths, predictions)
    accs = np.asarray([r['test_metrics']['accuracy'] for r in ok_folds], dtype=float)
    f1s = np.asarray([r['test_metrics']['macro_f1'] for r in ok_folds], dtype=float)

    return {
        'architecture': architecture,
        'display_name': Config.architecture_display_name(architecture),
        'ok': True,
        'params_total': ok_folds[0]['params_total'],
        'params_trainable': ok_folds[0]['params_trainable'],
        'train_seconds': float(sum(r['train_seconds'] for r in ok_folds)),
        'epochs_run': int(round(float(np.mean([r['epochs_run'] for r in ok_folds])))),
        'best_val_accuracy': float(np.mean([r['best_val_accuracy'] for r in ok_folds])),
        'final_train_accuracy': float(np.mean([r['final_train_accuracy'] for r in ok_folds])),
        'test_metrics': pooled,
        'fold_summaries': [
            {
                'fold': r.get('fold'),
                'n_test': r['test_metrics']['n_samples'],
                'accuracy': r['test_metrics']['accuracy'],
                'macro_f1': r['test_metrics']['macro_f1'],
                'balanced_accuracy': r['test_metrics']['balanced_accuracy'],
                'epochs_run': r['epochs_run'],
                'train_seconds': r['train_seconds'],
            }
            for r in ok_folds
        ],
        'cv': {
            'n_folds': int(n_folds),
            'n_folds_ok': len(ok_folds),
            'accuracy_per_fold': [float(v) for v in accs],
            'accuracy_mean': float(accs.mean()),
            'accuracy_std': float(accs.std(ddof=1)) if len(accs) > 1 else 0.0,
            'macro_f1_per_fold': [float(v) for v in f1s],
            'macro_f1_mean': float(f1s.mean()),
            'macro_f1_std': float(f1s.std(ddof=1)) if len(f1s) > 1 else 0.0,
        },
    }


def write_outputs(results, args, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    stem = f'architecture_comparison_{args.tag}'

    payload = {
        'tag': args.tag,
        'config': {
            'archs': args.archs,
            'epochs': args.epochs,
            'input_size': args.input_size,
            'batch_size': args.batch_size,
            'test_size': args.test_size,
            'validation_split': args.validation_split,
            'seed': args.seed,
            'max_samples': args.max_samples,
            'folds': args.folds,
            'device': 'cuda' if torch.cuda.is_available() else 'cpu',
        },
        'results': results,
    }
    with open(os.path.join(out_dir, f'{stem}.json'), 'w', encoding='utf-8') as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2)

    header = ['architecture', 'display_name', 'ok', 'params_M', 'train_seconds',
              'epochs_run', 'best_val_acc', 'test_acc', 'acc_ci95_low',
              'acc_ci95_high', 'balanced_acc', 'macro_f1', 'weighted_f1']
    if args.folds > 1:
        header += ['cv_folds', 'acc_mean', 'acc_std', 'macro_f1_mean', 'macro_f1_std']
    rows = []
    for item in results:
        if not item.get('ok'):
            rows.append([item['architecture'], '', False] + [''] * (len(header) - 3))
            continue
        m = item['test_metrics']
        row = [
            item['architecture'], item['display_name'], True,
            round(item['params_total'] / 1e6, 2), round(item['train_seconds'], 1),
            item['epochs_run'], round(item['best_val_accuracy'], 4),
            round(m['accuracy'], 4), round(m['accuracy_ci95'][0], 4),
            round(m['accuracy_ci95'][1], 4), round(m['balanced_accuracy'], 4),
            round(m['macro_f1'], 4), round(m['weighted_f1'], 4),
        ]
        if args.folds > 1:
            cv = item.get('cv', {})
            row += [
                cv.get('n_folds_ok', ''), round(cv.get('accuracy_mean', 0.0), 4),
                round(cv.get('accuracy_std', 0.0), 4),
                round(cv.get('macro_f1_mean', 0.0), 4),
                round(cv.get('macro_f1_std', 0.0), 4),
            ]
        rows.append(row)

    with open(os.path.join(out_dir, f'{stem}.csv'), 'w', encoding='utf-8-sig', newline='') as handle:
        writer = csv.writer(handle)
        writer.writerow(header)
        writer.writerows(rows)

    lines = [
        f'# 架构对比（tag={args.tag}）',
        '',
        (f'- 样本：{results[0].get("test_metrics", {}).get("n_samples", "?")} 张测试集'
         f'（测试集占 {args.test_size:.0%}，固定种子 {args.seed}）')
        if args.folds <= 1 else
        (f'- 样本：{results[0].get("test_metrics", {}).get("n_samples", "?")} 张'
         f'（{args.folds} 折分层交叉验证，汇总全部折外预测；种子 {args.seed}）'),
        f'- 训练轮数上限：{args.epochs}，输入 {args.input_size}px',
        '',
        '| 架构 | 参数量 | 测试准确率 | 95% CI | Balanced Acc | Macro-F1 | 训练耗时 |',
        '|---|---|---|---|---|---|---|',
    ]
    for item in results:
        if not item.get('ok'):
            lines.append(f'| {item["architecture"]} | - | 训练失败 | - | - | - | - |')
            continue
        m = item['test_metrics']
        lines.append(
            f'| {item["display_name"]} | {item["params_total"] / 1e6:.1f}M '
            f'| {m["accuracy"]:.2%} | [{m["accuracy_ci95"][0]:.2%}, {m["accuracy_ci95"][1]:.2%}] '
            f'| {m["balanced_accuracy"]:.2%} | {m["macro_f1"]:.4f} '
            f'| {item["train_seconds"]:.0f}s |'
        )
    lines.append('')
    if args.folds > 1:
        lines.append(f'## 各折表现（{args.folds} 折）')
        lines.append('')
        lines.append('| 架构 | 各折准确率 | 准确率均值±标准差 | Macro-F1 均值±标准差 |')
        lines.append('|---|---|---|---|')
        for item in results:
            if not item.get('ok') or 'cv' not in item:
                continue
            cv = item['cv']
            per_fold = ' / '.join(f'{v:.1%}' for v in cv['accuracy_per_fold'])
            lines.append(
                f'| {item["display_name"]} | {per_fold} '
                f'| {cv["accuracy_mean"]:.2%} ± {cv["accuracy_std"]:.2%} '
                f'| {cv["macro_f1_mean"]:.4f} ± {cv["macro_f1_std"]:.4f} |'
            )
        lines.append('')
    lines.append('> Macro-F1 / Balanced Acc 对类别不平衡更敏感（好图片仅占约 7%，'
                 '准确率会被"全判坏图"的策略抬高），建议以这两列为主做判断。')
    if args.folds > 1:
        lines.append('> 多折汇总指标由所有折外预测合并计算，每个样本只被预测一次；'
                     '标准差反映划分敏感性，标准差大说明该架构对训练集构成更敏感。')

    markdown = '\n'.join(lines) + '\n'
    with open(os.path.join(out_dir, f'{stem}.md'), 'w', encoding='utf-8') as handle:
        handle.write(markdown)

    return stem, markdown


def main():
    args = parse_args()
    out_dir = args.out_dir or Config.REPORT_DIR

    print('=' * 78)
    print('STM 图像分类 —— 多架构学习能力对比')
    print('=' * 78)
    print(f'设备: {"cuda" if torch.cuda.is_available() else "cpu"}   '
          f'架构: {", ".join(args.archs)}')

    t_data = time.time()
    features, labels = AnnotationManager().get_training_data()
    print(f'有效训练样本: {len(features)}  特征维度: {len(features[0]) if features else 0} '
          f'（耗时 {time.time() - t_data:.1f}s）')
    if len(features) < 50:
        print('样本过少（<50），终止。')
        return 1

    distribution = Counter(labels)
    print('类别分布: ' + ', '.join(f'{k}={v}' for k, v in distribution.most_common()))

    # 快速试跑：分层抽样
    if args.max_samples and args.max_samples < len(features):
        indices = np.arange(len(features))
        keep, _ = train_test_split(
            indices, train_size=args.max_samples,
            random_state=args.seed, stratify=labels,
        )
        keep = sorted(int(i) for i in keep)
        features = [features[i] for i in keep]
        labels = [labels[i] for i in keep]
        print(f'[快速模式] 抽样到 {len(features)} 张')

    # 外层划分：默认单次 8:2；--folds K 时为 K 折分层交叉验证
    encoded = LabelEncoder().fit_transform(labels)
    all_indices = np.arange(len(labels))

    if args.folds and args.folds >= 2:
        min_class = min(Counter(labels).values())
        if min_class < 2:
            print('最少类别样本不足 2 张，无法分层交叉验证，退回单次划分。')
            args.folds = 1
        elif args.folds > min_class:
            print(f'[警告] 最少类别只有 {min_class} 张，折数 {args.folds} → {min_class}')
            args.folds = min_class

    if args.folds and args.folds >= 2:
        from sklearn.model_selection import StratifiedKFold
        splitter = StratifiedKFold(
            n_splits=args.folds, shuffle=True, random_state=args.seed
        )
        splits = list(splitter.split(all_indices, encoded))
        print(f'{args.folds} 折分层交叉验证：每折训练 {len(splits[0][0])} 张 / '
              f'测试 {len(splits[0][1])} 张（共训练 {args.folds} 次/架构）')
    else:
        train_indices, test_indices = train_test_split(
            all_indices, test_size=args.test_size,
            random_state=args.seed, stratify=encoded,
        )
        splits = [(train_indices, test_indices)]
        print(f'训练集 {len(train_indices)} 张 / 测试集 {len(test_indices)} 张 '
              f'（测试集全程不参与训练）')

    n_folds = len(splits)
    results = []
    for architecture in args.archs:
        fold_results = []
        started = time.time()
        for fold, (train_indices, test_indices) in enumerate(splits):
            try:
                fold_results.append(run_one(
                    architecture, features, labels, train_indices, test_indices,
                    args, fold=fold, n_folds=n_folds,
                ))
            except Exception as error:
                print(f'    !! {architecture} 折 {fold + 1} 失败: '
                      f'{type(error).__name__}: {error}')
                fold_results.append({'architecture': architecture, 'ok': False,
                                     'fold': fold, 'error': str(error)})
        if n_folds == 1:
            results.append(fold_results[0])
        else:
            result = aggregate_folds(architecture, fold_results, n_folds)
            result['train_seconds'] = float(time.time() - started)
            results.append(result)
            if result.get('ok'):
                cv = result['cv']
                print(f'<<< {result["display_name"]} 汇总：准确率 '
                      f'{cv["accuracy_mean"]:.2%} ± {cv["accuracy_std"]:.2%}，'
                      f'Macro-F1 {cv["macro_f1_mean"]:.4f} ± {cv["macro_f1_std"]:.4f}，'
                      f'总耗时 {result["train_seconds"]:.0f}s')

    stem, markdown = write_outputs(results, args, out_dir)
    print()
    print(markdown)
    print(f'已输出: {os.path.join(out_dir, stem)}.json / .csv / .md')
    return 0


if __name__ == '__main__':
    sys.exit(main())
