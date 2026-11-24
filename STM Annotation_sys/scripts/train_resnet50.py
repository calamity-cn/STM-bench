# scripts/train_resnet50.py
"""STM 图像分类模型的训练与评估脚本（支持多种主干网络）。

用法示例：
    python scripts/train_resnet50.py --tag resnet50_ft
    python scripts/train_resnet50.py --arch efficientnet_b0 --tag effb0
    python scripts/train_resnet50.py --arch convnext_tiny --tag convnext
    python scripts/train_resnet50.py --arch swin_t --tag swin
    python scripts/train_resnet50.py --arch standard --tag cnn_baseline
    python scripts/train_resnet50.py --freeze-backbone --tag resnet50_frozen
    python scripts/train_resnet50.py --tag resnet50_ft --save-model

不传 --lr / --weight-decay 时按架构预设取值（见 Config.ARCHITECTURE_PRESETS）。
输出：在 --out-dir（默认 data/reports/<tag>）下生成 metrics.json 与训练历史，
便于后续做模型分析。四种架构的横向对比见 scripts/compare_architectures.py。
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
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

from config import Config
from core.annotation_manager import AnnotationManager
from models.stm_classifier import STMClassifierCNN


def parse_args():
    parser = argparse.ArgumentParser(description="训练/评估 STM 图像分类模型")
    parser.add_argument('--arch', default=Config.MODEL_ARCHITECTURE,
                        choices=Config.available_architecture_keys() + ['standard', 'light'],
                        help='主干网络：resnet50（默认）/ efficientnet_b0 / convnext_tiny '
                             '/ swin_t / standard（旧普通CNN）/ light')
    parser.add_argument('--input-size', type=int, default=Config.RESNET_INPUT_SIZE,
                        help='输入图像边长')
    parser.add_argument('--epochs', type=int, default=Config.MODEL_EPOCHS)
    parser.add_argument('--batch-size', type=int, default=16)
    parser.add_argument('--lr', type=float, default=None,
                        help='学习率；不传则按架构预设（Config.ARCHITECTURE_PRESETS）')
    parser.add_argument('--weight-decay', type=float, default=None,
                        help='权重衰减；不传则按架构预设')
    parser.add_argument('--validation-split', type=float, default=0.2)
    parser.add_argument('--freeze-backbone', action='store_true',
                        help='冻结主干，仅训练分类头（线性探针）')
    parser.add_argument('--class-weights', action='store_true',
                        help='使用类别加权交叉熵，缓解类别不平衡')
    parser.add_argument('--normalize-on-train', action='store_true',
                        help='标准化统计量仅取自训练集（避免数据泄漏）')
    parser.add_argument('--tag', default='run', help='本次运行标识，用于输出目录')
    parser.add_argument('--seed', type=int, default=42,
                        help='随机种子，固定后结果可复现')
    parser.add_argument('--out-dir', default=None)
    parser.add_argument('--save-model', action='store_true',
                        help='把训练结果写入 Config.MODEL_PATH（供主程序使用）')
    return parser.parse_args()


def set_seed(seed: int):
    """固定各随机源，保证实验可复现。"""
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


def evaluate(classifier, features, labels, indices, class_names):
    """在给定样本子集上评估，返回指标字典。"""
    subset = [features[i] for i in indices]
    results = classifier.predict_batch(subset)
    predictions = [pred for pred, _ in results]
    confidences = [conf for _, conf in results]
    truths = [labels[i] for i in indices]

    labels_present = [name for name in class_names if name in set(truths) | set(predictions)]
    matrix = confusion_matrix(truths, predictions, labels=labels_present)
    precision, recall, f1, support = precision_recall_fscore_support(
        truths, predictions, labels=labels_present, zero_division=0
    )

    correct = int(sum(1 for truth, pred in zip(truths, predictions) if truth == pred))
    ci_low, ci_high = wilson_interval(correct, len(truths))

    return {
        'n_samples': len(indices),
        'accuracy': float(accuracy_score(truths, predictions)),
        'accuracy_ci95': [float(ci_low), float(ci_high)],
        'macro_f1': float(f1_score(truths, predictions, average='macro', zero_division=0)),
        'weighted_f1': float(f1_score(truths, predictions, average='weighted', zero_division=0)),
        'mean_confidence': float(np.mean(confidences)) if confidences else 0.0,
        'labels': labels_present,
        'confusion_matrix': matrix.tolist(),
        'per_class': {
            name: {
                'precision': float(precision[i]),
                'recall': float(recall[i]),
                'f1': float(f1[i]),
                'support': int(support[i]),
            }
            for i, name in enumerate(labels_present)
        },
    }


def main():
    args = parse_args()
    set_seed(args.seed)
    out_dir = args.out_dir or os.path.join(Config.REPORT_DIR, args.tag)
    os.makedirs(out_dir, exist_ok=True)

    print('=' * 72)
    print('STM 图像分类模型训练 —— 配置')
    print('=' * 72)
    print(f'主干网络     : {args.arch}')
    print(f'随机种子     : {args.seed}')
    print(f'输入尺寸     : {args.input_size}x{args.input_size}')
    print(f'冻结主干     : {args.freeze_backbone}')
    print(f'epochs       : {args.epochs}')
    print(f'batch_size   : {args.batch_size}')
    print(f'learning_rate: {args.lr}')
    print(f'weight_decay : {args.weight_decay}')
    print('-' * 72)

    # 1) 数据
    print('正在提取特征……')
    t_data = time.time()
    annotation_manager = AnnotationManager()
    features, labels = annotation_manager.get_training_data()
    print(f'有效训练样本: {len(features)}  特征维度: {len(features[0]) if features else 0}'
          f'  （耗时 {time.time() - t_data:.1f}s）')
    if len(features) < 10:
        print('样本过少，终止。')
        return 1

    distribution = Counter(labels)
    print('类别分布:')
    for name, count in distribution.most_common():
        print(f'   {name:8s} {count:4d}')

    # 2) 复现 train() 内部的分层划分，以便定位验证集
    label_encoder = LabelEncoder().fit(labels)
    encoded = label_encoder.transform(labels)
    split_indices = np.arange(len(labels))
    train_indices, val_indices = train_test_split(
        split_indices, test_size=args.validation_split,
        random_state=42, stratify=encoded
    )

    # 3) 训练
    # 学习率 / 权重衰减未显式指定时，套用该架构的预设（大模型用得更保守）
    preset = Config.architecture_preset(args.arch)
    if args.lr is None:
        args.lr = preset['lr']
    if args.weight_decay is None:
        args.weight_decay = preset['weight_decay']
    print(f'架构: {args.arch}   学习率: {args.lr:g}   权重衰减: {args.weight_decay:g}')

    classifier = STMClassifierCNN(
        input_size=args.input_size,
        batch_size=args.batch_size,
        epochs=args.epochs,
        architecture=args.arch,
        freeze_backbone=args.freeze_backbone,
        class_weighted_loss=args.class_weights,
        normalize_on_train_only=args.normalize_on_train,
        learning_rate=args.lr,
        weight_decay=args.weight_decay,
        validation_split=args.validation_split,
    )
    total_params = None

    print('-' * 72)
    t0 = time.time()
    success, message = classifier.train(features, labels, verbose=1)
    elapsed = time.time() - t0

    if not success:
        print('训练失败:', message)
        return 1

    total_params = sum(p.numel() for p in classifier.model.parameters())
    trainable_params = sum(p.numel() for p in classifier.model.parameters() if p.requires_grad)
    print(f'训练完成，耗时 {elapsed:.1f}s')
    print(message)

    # 4) 评估
    class_names = classifier.class_names
    train_metrics = evaluate(classifier, features, labels, train_indices, class_names)
    val_metrics = evaluate(classifier, features, labels, val_indices, class_names)

    history = classifier.training_history or {}
    final_train_acc = history.get('accuracy', [0])[-1]
    best_val_acc = max(history.get('val_accuracy', [0]) or [0])

    summary = {
        'tag': args.tag,
        'config': {
            'architecture': args.arch,
            'input_size': args.input_size,
            'epochs': args.epochs,
            'batch_size': args.batch_size,
            'learning_rate': args.lr,
            'weight_decay': args.weight_decay,
            'validation_split': args.validation_split,
            'freeze_backbone': args.freeze_backbone,
            'class_weighted_loss': args.class_weights,
            'normalize_on_train_only': args.normalize_on_train,
            'seed': args.seed,
            'device': str(classifier.device),
        },
        'model': {
            'total_params': int(total_params),
            'trainable_params': int(trainable_params),
        },
        'dataset': {
            'n_samples': len(features),
            'n_features': len(features[0]),
            'n_train': len(train_indices),
            'n_val': len(val_indices),
            'class_distribution': dict(distribution),
        },
        'training': {
            'elapsed_seconds': elapsed,
            'epochs_run': len(history.get('accuracy', [])),
            'final_train_accuracy': float(final_train_acc),
            'best_val_accuracy': float(best_val_acc),
            'history': history,
        },
        'train_metrics': train_metrics,
        'val_metrics': val_metrics,
    }

    metrics_path = os.path.join(out_dir, 'metrics.json')
    with open(metrics_path, 'w', encoding='utf-8') as handle:
        json.dump(summary, handle, ensure_ascii=False, indent=2)

    print('=' * 72)
    print('评估结果')
    print('=' * 72)
    print(f'训练集准确率: {train_metrics["accuracy"]:.2%}   macro-F1: {train_metrics["macro_f1"]:.4f}')
    print(f'验证集准确率: {val_metrics["accuracy"]:.2%}   macro-F1: {val_metrics["macro_f1"]:.4f}'
          f'   weighted-F1: {val_metrics["weighted_f1"]:.4f}')
    print(f'验证集准确率 95% 置信区间: [{val_metrics["accuracy_ci95"][0]:.2%}, '
          f'{val_metrics["accuracy_ci95"][1]:.2%}]  (n={val_metrics["n_samples"]})')
    print(f'过拟合差距(训练-验证准确率): {train_metrics["accuracy"] - val_metrics["accuracy"]:+.2%}')
    print('\n各类别(验证集) precision / recall / f1 / support:')
    for name, stat in val_metrics['per_class'].items():
        print(f'   {name:8s} {stat["precision"]:.3f}  {stat["recall"]:.3f}  {stat["f1"]:.3f}  {stat["support"]}')
    print('\n验证集混淆矩阵 (行=真实, 列=预测):')
    print('   labels =', val_metrics['labels'])
    for row in val_metrics['confusion_matrix']:
        print('   ', row)

    if args.save_model:
        classifier.save_model(Config.MODEL_PATH)
        print(f'\n模型已保存到: {Config.MODEL_PATH}.pth')

    print(f'\n指标已写入: {metrics_path}')
    return 0


if __name__ == '__main__':
    sys.exit(main())
