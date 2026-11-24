# scripts/learning_curve.py
"""数据量-性能曲线（learning curve）实验。

回答的问题：把标注图片数量翻倍 / 增加几倍后，模型验证准确率能提升多少？

做法：
  1. 固定一个 75 样本的验证集（与 train_resnet50.py 完全一致，seed=42 /
     分层划分），保证所有数据量下的评估口径相同、可直接比较。
  2. 剩余样本作为"训练池"，按不同比例分层抽样（每类至少保留 1 张），
     分别在多个随机种子下训练 ResNet-50。
  3. 同时跑几个经典机器学习基线（逻辑回归 / SVM / 随机森林）作为对照，
     用于判断瓶颈到底是"数据量"还是"模型/特征"。
  4. 对 log2(n_train) 做线性拟合，给出"数据翻倍 -> 准确率 +X 个百分点"的
     经验斜率，并外推到当前数据量的 2x / 4x / 8x。

用法：
    python scripts/learning_curve.py
    python scripts/learning_curve.py --fractions 0.25,0.5,1.0 --seeds 0,1 --epochs 30
"""
import argparse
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
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.svm import SVC

from config import Config
from core.annotation_manager import AnnotationManager
from models.stm_classifier import STMClassifierCNN


# --------------------------------------------------------------------------
# 基础工具
# --------------------------------------------------------------------------
def parse_args():
    parser = argparse.ArgumentParser(description='STM 分类模型数据量-性能曲线实验')
    parser.add_argument('--fractions', default='0.125,0.25,0.5,0.75,1.0',
                        help='训练池抽样比例，逗号分隔')
    parser.add_argument('--seeds', default='0,1,2',
                        help='每个比例重复的随机种子，逗号分隔（用于估计波动）')
    parser.add_argument('--epochs', type=int, default=50,
                        help='每个子集的最大训练轮数（含早停）')
    parser.add_argument('--input-size', type=int, default=Config.RESNET_INPUT_SIZE)
    parser.add_argument('--batch-size', type=int, default=16)
    parser.add_argument('--validation-split', type=float, default=0.2,
                        help='固定验证集比例（与 train_resnet50.py 一致）')
    parser.add_argument('--arch', default='resnet50', choices=['resnet50', 'standard'])
    parser.add_argument('--skip-classical', action='store_true',
                        help='跳过经典机器学习基线')
    parser.add_argument('--min-per-class', type=int, default=2,
                        help='每个类别在训练子集中的最少样本数（需 >=2 才能分层划分）')
    parser.add_argument('--out-dir', default=None)
    parser.add_argument('--tag', default='learning_curve')
    return parser.parse_args()


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def stratified_subsample(indices, labels, fraction, seed, min_per_class=1):
    """分层抽取训练子集，保证每个类别至少出现 min_per_class 次。

    小类在低比例下若按比例取会直接消失（导致 macro-F1 无法计算），
    因此强制保底 1 张，实际样本数会略高于 fraction * n。
    """
    rng = np.random.RandomState(seed)
    buckets = {}
    for idx in indices:
        buckets.setdefault(labels[idx], []).append(idx)

    chosen = []
    for _, members in sorted(buckets.items()):
        members = sorted(members)
        rng.shuffle(members)
        take = max(min_per_class, int(round(len(members) * fraction)))
        chosen.extend(members[:min(take, len(members))])
    return sorted(chosen)


def wilson_interval(successes, total, z=1.96):
    if total == 0:
        return 0.0, 0.0
    p = successes / total
    denominator = 1 + z ** 2 / total
    centre = (p + z ** 2 / (2 * total)) / denominator
    half = z * math.sqrt(p * (1 - p) / total + z ** 2 / (4 * total ** 2)) / denominator
    return centre - half, centre + half


def bootstrap_ci(truths, predictions, metric, n_boot=1000, seed=0):
    """对验证样本做有放回重采样，估计指标的 95% 置信区间。"""
    rng = np.random.RandomState(seed)
    n = len(truths)
    values = []
    for _ in range(n_boot):
        pick = rng.randint(0, n, n)
        y_true = [truths[i] for i in pick]
        y_pred = [predictions[i] for i in pick]
        values.append(metric(y_true, y_pred))
    values.sort()
    return float(values[int(0.025 * n_boot)]), float(values[int(0.975 * n_boot)])


def accuracy_metric(truths, predictions):
    return float(accuracy_score(truths, predictions))


def macro_f1_metric(truths, predictions):
    return float(f1_score(truths, predictions, average='macro', zero_division=0))


def fit_log_curve(sizes, values):
    """对 log2(n) 做最小二乘线性拟合，返回斜率（每翻一倍数据的提升）。"""
    if len(sizes) < 2:
        return None
    x = np.log2(np.asarray(sizes, dtype=np.float64))
    y = np.asarray(values, dtype=np.float64)
    slope, intercept = np.polyfit(x, y, 1)
    prediction = slope * x + intercept
    ss_res = float(np.sum((y - prediction) ** 2))
    ss_tot = float(np.sum((y - y.mean()) ** 2))
    r2 = 1 - ss_res / ss_tot if ss_tot > 0 else 0.0
    return {'slope_per_doubling': float(slope), 'intercept': float(intercept), 'r2': float(r2)}


# --------------------------------------------------------------------------
# 主流程
# --------------------------------------------------------------------------
def main():
    args = parse_args()
    fractions = [float(v) for v in args.fractions.split(',')]
    seeds = [int(v) for v in args.seeds.split(',')]
    out_dir = args.out_dir or os.path.join(Config.REPORT_DIR, args.tag)
    os.makedirs(out_dir, exist_ok=True)

    torch.set_num_threads(max(1, os.cpu_count() or 1))

    print('=' * 78)
    print('STM 分类模型 —— 数据量-性能曲线实验')
    print('=' * 78)
    print(f'主干网络   : {args.arch}')
    print(f'抽样比例   : {fractions}')
    print(f'重复种子   : {seeds}')
    print(f'最大轮数   : {args.epochs}')
    print(f'输出目录   : {out_dir}')
    print('-' * 78)

    # 1) 一次性加载全部特征
    t0 = time.time()
    annotation_manager = AnnotationManager()
    features, labels = annotation_manager.get_training_data()
    print(f'有效样本: {len(features)}  特征维度: {len(features[0])}  '
          f'（加载耗时 {time.time() - t0:.1f}s）')
    distribution = Counter(labels)
    print('类别分布:', json.dumps(dict(distribution), ensure_ascii=False))

    # 2) 固定验证集（与 train_resnet50.py 完全一致的划分）
    label_encoder = LabelEncoder().fit(labels)
    encoded = label_encoder.transform(labels)
    all_indices = np.arange(len(labels))
    pool_indices, val_indices = train_test_split(
        all_indices, test_size=args.validation_split,
        random_state=42, stratify=encoded
    )
    val_indices = sorted(int(i) for i in val_indices)
    pool_indices = [int(i) for i in pool_indices]
    val_labels = [labels[i] for i in val_indices]
    print(f'固定验证集: {len(val_indices)} 样本   训练池: {len(pool_indices)} 样本')
    print(f'验证集类别分布: {json.dumps(dict(Counter(val_labels)), ensure_ascii=False)}')

    model_specs = [
        ('ResNet-50 (本模型)', 'resnet50'),
    ]
    if not args.skip_classical:
        model_specs += [
            ('逻辑回归 (特征)', 'logreg'),
            ('SVM-RBF (特征)', 'svm'),
            ('随机森林 (特征)', 'rf'),
        ]

    results = {name: [] for name, _ in model_specs}
    per_seed_records = []

    # 3) 逐比例 / 逐种子训练
    for fraction in fractions:
        for seed in seeds:
            subset = stratified_subsample(pool_indices, labels, fraction, seed,
                                          min_per_class=args.min_per_class)
            n_subset = len(subset)
            sub_features = [features[i] for i in subset]
            sub_labels = [labels[i] for i in subset]
            print('-' * 78)
            print(f'[比例 {fraction:g} | seed {seed}] 训练池子集 = {n_subset} 样本 '
                  f'(占训练池 {n_subset / len(pool_indices):.1%})')

            for display_name, kind in model_specs:
                t_start = time.time()
                if kind in ('resnet50', 'standard'):
                    set_seed(seed)
                    classifier = STMClassifierCNN(
                        input_size=args.input_size,
                        batch_size=args.batch_size,
                        epochs=args.epochs,
                        architecture=kind,
                        learning_rate=Config.RESNET_LEARNING_RATE,
                        weight_decay=Config.RESNET_WEIGHT_DECAY,
                        validation_split=0.2,
                    )
                    success, _ = classifier.train(sub_features, sub_labels, verbose=0)
                    if not success:
                        print(f'   {display_name}: 训练失败，跳过')
                        continue
                    val_results = classifier.predict_batch([features[i] for i in val_indices])
                    predictions = [pred for pred, _ in val_results]
                    train_results = classifier.predict_batch(sub_features)
                    train_acc = float(accuracy_score(
                        sub_labels, [p for p, _ in train_results]
                    ))
                    epochs_run = len((classifier.training_history or {}).get('accuracy', []))
                else:
                    matrix = np.asarray(sub_features, dtype=np.float64)
                    val_matrix = np.asarray([features[i] for i in val_indices], dtype=np.float64)
                    if kind == 'logreg':
                        model = make_pipeline(
                            StandardScaler(),
                            LogisticRegression(max_iter=5000),
                        )
                    elif kind == 'svm':
                        model = make_pipeline(
                            StandardScaler(),
                            SVC(kernel='rbf', C=10.0, gamma='scale'),
                        )
                    else:
                        model = RandomForestClassifier(
                            n_estimators=400, random_state=seed, n_jobs=-1
                        )
                    model.fit(matrix, sub_labels)
                    predictions = list(model.predict(val_matrix))
                    train_acc = float(accuracy_score(sub_labels, model.predict(matrix)))
                    epochs_run = 0

                elapsed = time.time() - t_start
                accuracy = float(accuracy_score(val_labels, predictions))
                macro_f1 = float(f1_score(
                    val_labels, predictions, average='macro', zero_division=0
                ))
                weighted_f1 = float(f1_score(
                    val_labels, predictions, average='weighted', zero_division=0
                ))
                results[display_name].append({
                    'fraction': fraction,
                    'seed': seed,
                    'n_train': n_subset,
                    'accuracy': accuracy,
                    'macro_f1': macro_f1,
                    'weighted_f1': weighted_f1,
                    'train_accuracy': train_acc,
                    'gap': train_acc - accuracy,
                    'epochs_run': epochs_run,
                    'elapsed_seconds': elapsed,
                    'predictions': predictions,
                })
                per_seed_records.append({
                    'model': display_name,
                    'fraction': fraction,
                    'seed': seed,
                    'n_train': n_subset,
                    'accuracy': accuracy,
                    'macro_f1': macro_f1,
                    'train_accuracy': train_acc,
                    'gap': train_acc - accuracy,
                })
                print(f'   {display_name:18s} n={n_subset:3d}  '
                      f'验证acc={accuracy:.2%}  macro-F1={macro_f1:.3f}  '
                      f'训练acc={train_acc:.2%}  耗时={elapsed:.1f}s')

    # 4) 聚合
    summary = {}
    for display_name, _ in model_specs:
        records = results[display_name]
        if not records:
            continue
        curve = []
        for fraction in fractions:
            group = [r for r in records if r['fraction'] == fraction]
            if not group:
                continue
            accuracies = [r['accuracy'] for r in group]
            macro_f1s = [r['macro_f1'] for r in group]
            gaps = [r['gap'] for r in group]
            n_train = group[0]['n_train']

            pooled_truths = val_labels * len(group)
            pooled_predictions = [p for r in group for p in r['predictions']]
            acc_ci = bootstrap_ci(pooled_truths, pooled_predictions, accuracy_metric)
            f1_ci = bootstrap_ci(pooled_truths, pooled_predictions, macro_f1_metric)

            correct = int(sum(1 for t, p in zip(val_labels, group[0]['predictions']) if t == p))
            wilson = wilson_interval(correct, len(val_labels))

            curve.append({
                'fraction': fraction,
                'n_train': n_train,
                'n_seeds': len(group),
                'accuracy_mean': float(np.mean(accuracies)),
                'accuracy_std': float(np.std(accuracies)),
                'macro_f1_mean': float(np.mean(macro_f1s)),
                'macro_f1_std': float(np.std(macro_f1s)),
                'gap_mean': float(np.mean(gaps)),
                'train_accuracy_mean': float(np.mean([r['train_accuracy'] for r in group])),
                'accuracy_ci95_bootstrap': [acc_ci[0], acc_ci[1]],
                'macro_f1_ci95_bootstrap': [f1_ci[0], f1_ci[1]],
                'accuracy_ci95_wilson_seed0': [wilson[0], wilson[1]],
                'elapsed_seconds_mean': float(np.mean([r['elapsed_seconds'] for r in group])),
            })

        summary[display_name] = {
            'curve': curve,
            'fit_accuracy': fit_log_curve(
                [c['n_train'] for c in curve], [c['accuracy_mean'] for c in curve]
            ),
            'fit_macro_f1': fit_log_curve(
                [c['n_train'] for c in curve], [c['macro_f1_mean'] for c in curve]
            ),
        }

    # 5) 外推预测（仅基于 log 线性拟合，指示性）
    projection = {}
    n_full = len(pool_indices)
    for display_name, stats in summary.items():
        fit = stats['fit_macro_f1']
        fit_acc = stats['fit_accuracy']
        if not fit or not fit_acc:
            continue
        projection[display_name] = []
        for multiplier in (1, 2, 4, 8):
            size = n_full * multiplier
            projection[display_name].append({
                'multiplier': multiplier,
                'n_train': size,
                'total_images_needed': int(round(size / (1 - args.validation_split))),
                'predicted_accuracy': float(fit_acc['slope_per_doubling'] * math.log2(size)
                                            + fit_acc['intercept']),
                'predicted_macro_f1': float(fit['slope_per_doubling'] * math.log2(size)
                                            + fit['intercept']),
            })

    payload = {
        'config': {
            'architecture': args.arch,
            'input_size': args.input_size,
            'epochs': args.epochs,
            'batch_size': args.batch_size,
            'validation_split': args.validation_split,
            'fractions': fractions,
            'seeds': seeds,
            'n_pool': len(pool_indices),
            'n_val': len(val_indices),
            'n_total': len(features),
        },
        'class_distribution': dict(distribution),
        'val_class_distribution': dict(Counter(val_labels)),
        'summary': summary,
        'projection': projection,
        'per_seed_records': per_seed_records,
    }
    json_path = os.path.join(out_dir, 'learning_curve.json')
    with open(json_path, 'w', encoding='utf-8') as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2)

    # 6) 打印结论表
    print()
    print('=' * 78)
    print('数据量-性能曲线汇总（各比例跨种子均值 ± 标准差）')
    print('=' * 78)
    for display_name, stats in summary.items():
        print(f'\n{display_name}')
        print(f"  {'训练样本':>8} {'验证acc':>16} {'macro-F1':>16} {'训练-验证差距':>14}")
        for point in stats['curve']:
            print(f"  {point['n_train']:>8} "
                  f"{point['accuracy_mean']:>10.2%}±{point['accuracy_std']:.1%} "
                  f"{point['macro_f1_mean']:>10.3f}±{point['macro_f1_std']:.3f} "
                  f"{point['gap_mean']:>13.2%}")
        if stats['fit_accuracy']:
            print(f"  拟合: 数据每翻一倍 -> 验证准确率 "
                  f"{stats['fit_accuracy']['slope_per_doubling']:+.2%} "
                  f"(R²={stats['fit_accuracy']['r2']:.3f})")
        if stats['fit_macro_f1']:
            print(f"  拟合: 数据每翻一倍 -> macro-F1 "
                  f"{stats['fit_macro_f1']['slope_per_doubling']:+.4f} "
                  f"(R²={stats['fit_macro_f1']['r2']:.3f})")

    print()
    print('=' * 78)
    print('外推预测（基于 log2(n) 线性拟合，仅供参考）')
    print('=' * 78)
    for display_name, points in projection.items():
        print(f'\n{display_name}')
        print(f"  {'倍数':>4} {'训练样本':>8} {'需标注图片总数':>14} {'预测验证acc':>12} {'预测macro-F1':>13}")
        for point in points:
            print(f"  {point['multiplier']:>4} {point['n_train']:>8} "
                  f"{point['total_images_needed']:>14} "
                  f"{point['predicted_accuracy']:>11.2%} "
                  f"{point['predicted_macro_f1']:>13.3f}")

    print(f'\n结果已写入: {json_path}')
    return 0


if __name__ == '__main__':
    sys.exit(main())
