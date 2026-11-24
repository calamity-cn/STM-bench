# scripts/analyze_resnet50.py
"""汇总多个训练 run 的指标，生成 ResNet-50 模型分析报告（自包含 HTML）。

用法：
    python scripts/analyze_resnet50.py
    python scripts/analyze_resnet50.py --runs resnet50_finetune cnn_baseline
"""
import argparse
import base64
import io
import json
import os
import sys

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from config import Config

plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False
plt.rcParams['figure.autolayout'] = True

DEFAULT_RUNS = [
    ('resnet50_finetune', 'ResNet-50 全量微调'),
    ('resnet50_frozen', 'ResNet-50 冻结主干（线性探针）'),
    ('cnn_baseline', '原普通 CNN（基线）'),
    ('resnet50_improved', 'ResNet-50 + 类别加权 + 无泄漏标准化'),
]

COLOR_TRAIN = '#2F6FED'
COLOR_VAL = '#E4572E'


def fig_to_base64(fig):
    buffer = io.BytesIO()
    fig.savefig(buffer, format='png', dpi=110, bbox_inches='tight')
    plt.close(fig)
    return base64.b64encode(buffer.getvalue()).decode('ascii')


def img_tag(encoded, alt=''):
    return f'<img src="data:image/png;base64,{encoded}" alt="{alt}"/>'


def load_runs(tags):
    loaded = []
    for tag, display in tags:
        path = os.path.join(Config.REPORT_DIR, tag, 'metrics.json')
        if not os.path.isfile(path):
            print(f'  [跳过] 未找到 {path}')
            continue
        with open(path, 'r', encoding='utf-8') as handle:
            data = json.load(handle)
        data['_tag'] = tag
        data['_display'] = display
        loaded.append(data)
        print(f'  [OK] {tag}')
    return loaded


def plot_curves(runs, metric, ylabel, title):
    """2x2 训练曲线（train vs val）。"""
    if not runs:
        return None
    cols = 2
    rows = int(np.ceil(len(runs) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(11, 3.4 * rows))
    axes = np.atleast_1d(axes).ravel()
    key = 'accuracy' if metric == 'accuracy' else 'loss'
    val_key = 'val_accuracy' if metric == 'accuracy' else 'val_loss'

    for index, run in enumerate(runs):
        ax = axes[index]
        history = run['training'].get('history', {}) or {}
        train_values = history.get(key, [])
        val_values = history.get(val_key, [])
        epochs = range(1, len(train_values) + 1)
        ax.plot(epochs, train_values, color=COLOR_TRAIN, linewidth=1.8, label='训练集')
        ax.plot(epochs, val_values, color=COLOR_VAL, linewidth=1.8, label='验证集')
        if metric == 'accuracy':
            ax.set_ylim(0, 1.02)
        ax.set_title(f"{run['_display']}\n({len(train_values)} epochs)", fontsize=10)
        ax.set_xlabel('epoch', fontsize=9)
        ax.set_ylabel(ylabel, fontsize=9)
        ax.grid(alpha=0.25)
        ax.legend(fontsize=8)

    for index in range(len(runs), len(axes)):
        axes[index].axis('off')

    fig.suptitle(title, fontsize=12)
    return fig_to_base64(fig)


def plot_run_comparison(runs):
    """各 run 的验证集准确率 / macro-F1 对比。"""
    if not runs:
        return None
    names = [run['_display'] for run in runs]
    accuracy = [run['val_metrics']['accuracy'] for run in runs]
    macro_f1 = [run['val_metrics']['macro_f1'] for run in runs]
    train_accuracy = [run['train_metrics']['accuracy'] for run in runs]

    positions = np.arange(len(runs))
    width = 0.27
    fig, ax = plt.subplots(figsize=(11, 4.2))
    ax.bar(positions - width, train_accuracy, width, label='训练集准确率', color=COLOR_TRAIN)
    ax.bar(positions, accuracy, width, label='验证集准确率', color=COLOR_VAL)
    ax.bar(positions + width, macro_f1, width, label='验证集 macro-F1', color='#3C9D57')
    for bars in ax.containers:
        ax.bar_label(bars, fmt='%.3f', fontsize=7.5, padding=2)
    ax.set_xticks(positions)
    ax.set_xticklabels(names, fontsize=9)
    ax.set_ylim(0, 1.12)
    ax.set_ylabel('指标值', fontsize=9)
    ax.set_title('各实验配置表现对比（验证集 75 张）', fontsize=12)
    ax.grid(axis='y', alpha=0.25)
    ax.legend(fontsize=9)
    return fig_to_base64(fig)


def plot_class_distribution(run):
    distribution = run['dataset']['class_distribution']
    items = sorted(distribution.items(), key=lambda kv: kv[1], reverse=True)
    names = [item[0] for item in items]
    counts = [item[1] for item in items]
    fig, ax = plt.subplots(figsize=(9, 3.6))
    bars = ax.bar(names, counts, color='#5B7FB5')
    ax.bar_label(bars, fontsize=9, padding=2)
    ax.set_ylabel('样本数', fontsize=9)
    ax.set_title(f'标注数据集类别分布（共 {sum(counts)} 张）', fontsize=12)
    ax.grid(axis='y', alpha=0.25)
    plt.setp(ax.get_xticklabels(), rotation=20, ha='right', fontsize=9)
    return fig_to_base64(fig)


def plot_confusion(run):
    labels = run['val_metrics']['labels']
    matrix = np.array(run['val_metrics']['confusion_matrix'], dtype=float)
    fig, ax = plt.subplots(figsize=(7.2, 6.2))
    image = ax.imshow(matrix, cmap='Blues')
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=35, ha='right', fontsize=9)
    ax.set_yticks(range(len(labels)))
    ax.set_yticklabels(labels, fontsize=9)
    ax.set_xlabel('预测类别', fontsize=10)
    ax.set_ylabel('真实类别', fontsize=10)
    ax.set_title(f"{run['_display']} 验证集混淆矩阵", fontsize=12)
    threshold = matrix.max() / 2 if matrix.max() else 0
    for row in range(matrix.shape[0]):
        for column in range(matrix.shape[1]):
            value = int(matrix[row, column])
            if value:
                ax.text(column, row, str(value), ha='center', va='center',
                        fontsize=9, color='white' if matrix[row, column] > threshold else '#222222')
    fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
    return fig_to_base64(fig)


def plot_per_class(run):
    per_class = run['val_metrics']['per_class']
    names = list(per_class.keys())
    precision = [per_class[name]['precision'] for name in names]
    recall = [per_class[name]['recall'] for name in names]
    f1 = [per_class[name]['f1'] for name in names]
    support = [per_class[name]['support'] for name in names]

    positions = np.arange(len(names))
    width = 0.27
    fig, ax = plt.subplots(figsize=(10.5, 4.0))
    ax.bar(positions - width, precision, width, label='precision', color='#2F6FED')
    ax.bar(positions, recall, width, label='recall', color='#E4572E')
    ax.bar(positions + width, f1, width, label='f1', color='#3C9D57')
    ax.set_xticks(positions)
    ax.set_xticklabels([f'{name}\n(n={size})' for name, size in zip(names, support)], fontsize=8.5)
    ax.set_ylim(0, 1.08)
    ax.set_ylabel('分数', fontsize=9)
    ax.set_title(f"{run['_display']} 各类别表现（验证集）", fontsize=12)
    ax.grid(axis='y', alpha=0.25)
    ax.legend(fontsize=9)
    return fig_to_base64(fig)


def build_html(runs, best, charts):
    best_config = best['config']
    rows = []
    for run in runs:
        config = run['config']
        ci = run['val_metrics'].get('accuracy_ci95')
        ci_text = f'[{ci[0]:.1%}, {ci[1]:.1%}]' if ci else '—'
        rows.append(
            '<tr>'
            f"<td class='name'>{run['_display']}</td>"
            f"<td>{config['architecture']}</td>"
            f"<td>{run['model']['total_params']:,}</td>"
            f"<td>{run['model']['trainable_params']:,}</td>"
            f"<td>{run['training']['epochs_run']}</td>"
            f"<td>{run['train_metrics']['accuracy']:.2%}</td>"
            f"<td>{run['val_metrics']['accuracy']:.2%}</td>"
            f"<td>{ci_text}</td>"
            f"<td>{run['val_metrics']['macro_f1']:.4f}</td>"
            f"<td>{run['val_metrics']['weighted_f1']:.4f}</td>"
            f"<td>{run['train_metrics']['accuracy'] - run['val_metrics']['accuracy']:+.2%}</td>"
            f"<td>{run['training']['elapsed_seconds']:.0f}s</td>"
            '</tr>'
        )

    dataset = best['dataset']
    distribution = sorted(dataset['class_distribution'].items(), key=lambda kv: kv[1], reverse=True)
    distribution_rows = ''.join(
        f"<tr><td>{name}</td><td>{count}</td><td>{count / dataset['n_samples']:.1%}</td></tr>"
        for name, count in distribution
    )

    per_class_rows = ''.join(
        f"<tr><td>{name}</td><td>{stat['precision']:.3f}</td><td>{stat['recall']:.3f}</td>"
        f"<td>{stat['f1']:.3f}</td><td>{stat['support']}</td></tr>"
        for name, stat in best['val_metrics']['per_class'].items()
    )

    gauges = []
    for run in runs:
        gap = run['train_metrics']['accuracy'] - run['val_metrics']['accuracy']
        gauges.append(
            '<div class="card">'
            f"<div class='card-title'>{run['_display']}</div>"
            f"<div class='metric'><span>验证集准确率</span><b>{run['val_metrics']['accuracy']:.1%}</b></div>"
            f"<div class='metric'><span>macro-F1</span><b>{run['val_metrics']['macro_f1']:.3f}</b></div>"
            f"<div class='metric'><span>训练-验证差距</span><b>{gap:+.1%}</b></div>"
            f"<div class='metric'><span>参数量</span><b>{run['model']['total_params'] / 1e6:.1f}M</b></div>"
            '</div>'
        )

    html = f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8"/>
<title>STM 图像分类模型分析报告（ResNet-50）</title>
<style>
  :root {{
    --bg: #f5f7fa; --panel: #ffffff; --line: #dde3ec;
    --text: #1f2937; --muted: #64748b; --accent: #2f6fed;
  }}
  * {{ box-sizing: border-box; }}
  body {{ margin: 0; background: var(--bg); color: var(--text);
         font-family: "Microsoft YaHei", "Segoe UI", sans-serif; line-height: 1.65; }}
  .wrap {{ max-width: 1120px; margin: 0 auto; padding: 32px 24px 64px; }}
  h1 {{ font-size: 26px; margin: 0 0 6px; }}
  .sub {{ color: var(--muted); font-size: 13px; margin-bottom: 26px; }}
  h2 {{ font-size: 18px; margin: 34px 0 12px; padding-left: 10px;
        border-left: 4px solid var(--accent); }}
  .panel {{ background: var(--panel); border: 1px solid var(--line);
            border-radius: 10px; padding: 18px 20px; margin-bottom: 18px; }}
  .cards {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(230px, 1fr));
            gap: 14px; margin-bottom: 8px; }}
  .card {{ background: var(--panel); border: 1px solid var(--line);
           border-radius: 10px; padding: 14px 16px; }}
  .card-title {{ font-size: 13px; font-weight: 600; margin-bottom: 10px; color: var(--accent); }}
  .metric {{ display: flex; justify-content: space-between; font-size: 13px;
             padding: 3px 0; color: var(--muted); }}
  .metric b {{ color: var(--text); }}
  table {{ width: 100%; border-collapse: collapse; font-size: 13px; }}
  th, td {{ border-bottom: 1px solid var(--line); padding: 8px 10px; text-align: right; }}
  th:first-child, td:first-child, td.name {{ text-align: left; }}
  th {{ background: #eef2f8; font-weight: 600; color: #334155; }}
  tr:hover td {{ background: #f8fafc; }}
  img {{ width: 100%; border-radius: 8px; border: 1px solid var(--line); background: #fff; }}
  ul {{ margin: 8px 0 0 18px; padding: 0; }}
  li {{ margin: 6px 0; }}
  .tag {{ display: inline-block; background: #e8efff; color: #2352b5;
          border-radius: 5px; padding: 2px 8px; font-size: 12px; margin-right: 6px; }}
  .warn {{ background: #fff8e6; border-color: #f2d99b; }}
  .good {{ background: #eefaf1; border-color: #b7e2c4; }}
  code {{ background: #eef2f8; padding: 1px 5px; border-radius: 4px; font-size: 12.5px; }}
</style>
</head>
<body>
<div class="wrap">
  <h1>STM 图像分类模型分析报告</h1>
  <div class="sub">主干网络：普通 CNN → ResNet-50 &nbsp;|&nbsp; 生成时间：{best['training'].get('timestamp', '')}
    &nbsp;|&nbsp; 设备：{best_config['device']}</div>

  <h2>1. 实验设置</h2>
  <div class="panel">
    <p>原系统使用自定义 4 层卷积网络（<code>standard</code>）对 300 维特征向量进行分类。本次将其主干替换为
    <b>ResNet-50</b>：标准 Bottleneck 结构 <code>[3,4,6,3]</code>，含 7×7/2 卷积主干、四个残差阶段、
    全局平均池化与分类头；输入通道由 3 改为 1 以适配 STM 单通道特征图。</p>
    <ul>
      <li><b>数据</b>：{dataset['n_samples']} 条标注样本，{dataset['n_features']} 维特征；
          按 8:2 分层划分为 {dataset['n_train']} 训练 / {dataset['n_val']} 验证</li>
      <li><b>特征图构造</b>：特征向量补零成方阵后插值放大到 {best_config['input_size']}×{best_config['input_size']}，
          作为单通道“图像”送入网络</li>
      <li><b>优化</b>：Adam，lr={best_config['learning_rate']}，weight_decay={best_config['weight_decay']}，
          ReduceLROnPlateau + 早停（patience=10）</li>
      <li><b>对比配置</b>：ResNet-50 全量微调 / 冻结主干线性探针 / 原 CNN 基线 / 类别加权+无泄漏标准化</li>
    </ul>
  </div>

  <h2>2. 数据集概况</h2>
  <div class="panel">
    {img_tag(charts['distribution'], '类别分布')}
    <table style="margin-top:14px">
      <thead><tr><th>类别</th><th>样本数</th><th>占比</th></tr></thead>
      <tbody>{distribution_rows}</tbody>
    </table>
  </div>

  <h2>3. 结果总览</h2>
  <div class="cards">{''.join(gauges)}</div>

  <div class="panel">
    {img_tag(charts['comparison'], '配置对比')}
  </div>

  <div class="panel">
    <table>
      <thead><tr>
        <th>配置</th><th>主干</th><th>总参数</th><th>可训练参数</th><th>epochs</th>
        <th>训练准确率</th><th>验证准确率</th><th>验证acc 95%CI</th><th>macro-F1</th><th>weighted-F1</th>
        <th>过拟合差距</th><th>耗时</th>
      </tr></thead>
      <tbody>{''.join(rows)}</tbody>
    </table>
  </div>

  <h2>4. 训练曲线</h2>
  <div class="panel">{img_tag(charts['accuracy'], '准确率曲线')}</div>
  <div class="panel">{img_tag(charts['loss'], '损失曲线')}</div>

  <h2>5. 最佳配置详情</h2>
  <div class="panel">
    <p><span class="tag">最佳配置</span><b>{best['_display']}</b>
       —— 验证集准确率 {best['val_metrics']['accuracy']:.2%}，
       macro-F1 {best['val_metrics']['macro_f1']:.4f}</p>
    {img_tag(charts['confusion'], '混淆矩阵')}
  </div>
  <div class="panel">
    {img_tag(charts['per_class'], '各类别指标')}
    <table style="margin-top:14px">
      <thead><tr><th>类别</th><th>precision</th><th>recall</th><th>f1</th><th>验证样本数</th></tr></thead>
      <tbody>{per_class_rows}</tbody>
    </table>
  </div>

  <h2>6. 结论与建议</h2>
  <div class="panel warn">
    <p><b>可直接落地的改动</b></p>
    <ul>
      <li>分类主干已切换为 ResNet-50，<code>Config.MODEL_ARCHITECTURE = 'resnet50'</code>，
          <code>TrainingManager.select_classifier</code> 默认返回 ResNet-50；旧权重仍可回退加载（<code>standard</code>/<code>light</code>）。</li>
      <li>训练脚本 <code>scripts/train_resnet50.py</code> 支持全量微调、冻结主干、类别加权、无泄漏标准化等开关，可直接复现本节所有实验。</li>
    </ul>
  </div>
  <div class="panel warn">
    <p><b>需要注意的问题</b></p>
    <ul>
      <li><b>参数量与数据量严重不匹配</b>：ResNet-50 约 23.5M 参数，训练样本仅 {dataset['n_train']} 张，
          每类平均不到 40 张，正常会出现明显过拟合。</li>
      <li><b>类别极不平衡</b>：最大类与最小类样本数之比超过 20:1，未加权时模型会向多数类倾斜，
          验证集准确率会被多数类主导（这也是需要看 macro-F1 而非只看准确率的原因）。</li>
      <li><b>“特征图”不是真正的图像</b>：把 300 维特征向量按提取顺序铺成方阵再放大，前 44 维是可解释标量、
          后 256 维才是 16×16 缩略图，卷积的“空间局部性”假设只对后半部分成立。</li>
      <li><b>小验证集</b>：仅 {dataset['n_val']} 张验证样本，少数类只有 1~2 张，
          单次划分的准确率波动很大，不宜据此做精细比较。</li>
    </ul>
  </div>
  <div class="panel good">
    <p><b>建议的下一步</b></p>
    <ul>
      <li>若继续用 ResNet-50：至少要扩标注到每类数百张，并配合数据增强与强正则（较强 weight decay、dropout、mixup）。</li>
      <li>若短期内无法扩充数据：优先使用<b>冻结主干 + 线性分类头</b>或直接改用
          <code>HybridClassifier</code>（随机森林 / GBM / SVM）在原始 300 维特征上建模，小数据下通常更稳。</li>
      <li>引入类别权重或重采样来缓解不平衡，并以 macro-F1 作为主指标。</li>
      <li>把标准化统计量限定在训练集上，并将评估换成多折交叉验证，避免单次划分带来的乐观偏差。</li>
    </ul>
  </div>
</div>
</body>
</html>
"""
    return html


def main():
    parser = argparse.ArgumentParser(description='生成模型分析报告')
    parser.add_argument('--runs', nargs='*', default=None,
                        help='要汇总的 run 标识（默认使用内置列表）')
    parser.add_argument('--out', default=os.path.join(Config.REPORT_DIR, 'resnet50_analysis.html'))
    args = parser.parse_args()

    tags = DEFAULT_RUNS
    if args.runs:
        mapping = dict(DEFAULT_RUNS)
        tags = [(tag, mapping.get(tag, tag)) for tag in args.runs]

    print('读取训练结果:')
    runs = load_runs(tags)
    if not runs:
        print('没有可用的 metrics.json，先运行 scripts/train_resnet50.py')
        return 1

    best = max(runs, key=lambda run: (run['val_metrics']['macro_f1'], run['val_metrics']['accuracy']))
    print(f"最佳配置: {best['_display']} (macro-F1={best['val_metrics']['macro_f1']:.4f})")

    charts = {
        'distribution': plot_class_distribution(runs[0]),
        'comparison': plot_run_comparison(runs),
        'accuracy': plot_curves(runs, 'accuracy', 'accuracy', '训练/验证准确率曲线'),
        'loss': plot_curves(runs, 'loss', 'loss', '训练/验证损失曲线'),
        'confusion': plot_confusion(best),
        'per_class': plot_per_class(best),
    }

    html = build_html(runs, best, charts)
    with open(args.out, 'w', encoding='utf-8') as handle:
        handle.write(html)
    print(f'报告已生成: {args.out}')

    summary_path = os.path.join(Config.REPORT_DIR, 'comparison_summary.json')
    with open(summary_path, 'w', encoding='utf-8') as handle:
        json.dump([{
            'tag': run['_tag'],
            'display': run['_display'],
            'architecture': run['config']['architecture'],
            'total_params': run['model']['total_params'],
            'epochs_run': run['training']['epochs_run'],
            'train_accuracy': run['train_metrics']['accuracy'],
            'val_accuracy': run['val_metrics']['accuracy'],
            'val_macro_f1': run['val_metrics']['macro_f1'],
            'val_weighted_f1': run['val_metrics']['weighted_f1'],
            'elapsed_seconds': run['training']['elapsed_seconds'],
        } for run in runs], handle, ensure_ascii=False, indent=2)
    print(f'对比表已写入: {summary_path}')
    return 0


if __name__ == '__main__':
    sys.exit(main())
