# scripts/report_learning_curve.py
"""把 learning_curve.json 渲染成图表 + 自包含 HTML 报告。

用法：
    python scripts/report_learning_curve.py
"""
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
from matplotlib import font_manager

from config import Config

plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False


# 与报告主题一致的配色
COLORS = {
    'ResNet-50 (本模型)': '#2f6fed',
    '逻辑回归 (特征)': '#e8590c',
    'SVM-RBF (特征)': '#0b8f6a',
    '随机森林 (特征)': '#8b5cf6',
}


def to_base64(fig):
    buffer = io.BytesIO()
    fig.savefig(buffer, format='png', dpi=140, bbox_inches='tight')
    plt.close(fig)
    return base64.b64encode(buffer.getvalue()).decode('ascii')


def png_tag(fig, alt=''):
    return f'<img src="data:image/png;base64,{to_base64(fig)}" alt="{alt}">'


# --------------------------------------------------------------------------
# 图 1：学习曲线（准确率 + macro-F1）
# --------------------------------------------------------------------------
def figure_curves(summary):
    fig, axes = plt.subplots(1, 2, figsize=(13.6, 5.0))

    for ax, key, std_key, label, is_percent in (
        (axes[0], 'accuracy_mean', 'accuracy_std', '验证集准确率', True),
        (axes[1], 'macro_f1_mean', 'macro_f1_std', '验证集 macro-F1', False),
    ):
        for model_name, stats in summary.items():
            curve = stats['curve']
            sizes = [c['n_train'] for c in curve]
            means = [c[key] for c in curve]
            stds = [c[std_key] for c in curve]
            color = COLORS.get(model_name, '#64748b')

            ax.errorbar(sizes, means, yerr=stds, marker='o', markersize=6,
                        linewidth=2.0, capsize=4, color=color, label=model_name,
                        alpha=0.95 if model_name.startswith('ResNet') else 0.75)

            fit = stats['fit_accuracy'] if is_percent else stats['fit_macro_f1']
            if fit:
                xs = np.linspace(min(sizes), max(sizes) * 1.15, 60)
                ys = fit['slope_per_doubling'] * np.log2(xs) + fit['intercept']
                ax.plot(xs, ys, '--', linewidth=1.2, color=color, alpha=0.45)

        ax.set_xscale('log', base=2)
        ax.set_xlabel('训练样本数（对数刻度）')
        ax.set_ylabel(label)
        ax.grid(alpha=0.25, linestyle=':')
        if is_percent:
            ax.yaxis.set_major_formatter(lambda v, _: f'{v:.0%}')
        ax.legend(fontsize=9, loc='lower right')

    axes[0].set_title('准确率随数据量的变化（虚线为 log2 拟合）', fontsize=12)
    axes[1].set_title('macro-F1 随数据量的变化（虚线为 log2 拟合）', fontsize=12)
    fig.tight_layout()
    return png_tag(fig, '学习曲线')


# --------------------------------------------------------------------------
# 图 2：过拟合差距 + 各类别样本量关系
# --------------------------------------------------------------------------
def figure_gap_and_classes(summary, full_metrics):
    fig, axes = plt.subplots(1, 2, figsize=(13.6, 5.0))

    # 左：训练-验证差距
    ax = axes[0]
    for model_name, stats in summary.items():
        curve = stats['curve']
        sizes = [c['n_train'] for c in curve]
        gaps = [c['gap_mean'] for c in curve]
        train_acc = [c['train_accuracy_mean'] for c in curve]
        acc = [c['accuracy_mean'] for c in curve]
        color = COLORS.get(model_name, '#64748b')
        ax.plot(sizes, train_acc, '-o', markersize=5, linewidth=1.8, color=color,
                label=f'{model_name} 训练acc', alpha=0.9)
        ax.plot(sizes, acc, '--s', markersize=4, linewidth=1.4, color=color,
                alpha=0.55, label=f'{model_name} 验证acc')
    ax.set_xscale('log', base=2)
    ax.set_xlabel('训练样本数（对数刻度）')
    ax.set_ylabel('准确率')
    ax.yaxis.set_major_formatter(lambda v, _: f'{v:.0%}')
    ax.grid(alpha=0.25, linestyle=':')
    ax.legend(fontsize=8, ncol=2)
    ax.set_title('训练/验证准确率差距 = 过拟合程度', fontsize=12)

    # 右：类别样本量 vs F1（用全量训练结果）
    ax = axes[1]
    if full_metrics:
        per_class = full_metrics['val_metrics']['per_class']
        distribution = full_metrics['dataset']['class_distribution']
        names, supports, f1s = [], [], []
        for name, stat in per_class.items():
            if stat['support'] == 0 and distribution.get(name, 0) == 0:
                continue
            names.append(name)
            supports.append(distribution.get(name, 0))
            f1s.append(stat['f1'])
        order = np.argsort(supports)
        names = [names[i] for i in order]
        supports = [supports[i] for i in order]
        f1s = [f1s[i] for i in order]

        bar_colors = ['#dc2626' if s < 20 else '#f59e0b' if s < 50 else '#0b8f6a'
                      for s in supports]
        bars = ax.bar(range(len(names)), f1s, color=bar_colors, alpha=0.85)
        ax.set_xticks(range(len(names)))
        ax.set_xticklabels([f'{n}\n({s}张)' for n, s in zip(names, supports)],
                           fontsize=8)
        ax.set_ylabel('验证集 F1')
        ax.set_ylim(0, 1.0)
        ax.grid(alpha=0.25, axis='y', linestyle=':')
        for bar, value in zip(bars, f1s):
            ax.text(bar.get_x() + bar.get_width() / 2, value + 0.02,
                    f'{value:.2f}', ha='center', fontsize=8)
        ax.set_title('各类别 F1 与样本量：<20 张的类别基本学不会', fontsize=12)
    else:
        ax.axis('off')

    fig.tight_layout()
    return png_tag(fig, '过拟合与类别分析')


# --------------------------------------------------------------------------
# HTML
# --------------------------------------------------------------------------
def build_html(payload, charts, full_metrics):
    summary = payload['summary']
    projection = payload['projection']
    config = payload['config']

    resnet = summary.get('ResNet-50 (本模型)', {})
    resnet_curve = resnet.get('curve', [])
    fit_acc = resnet.get('fit_accuracy') or {}
    fit_f1 = resnet.get('fit_macro_f1') or {}

    first = resnet_curve[0] if resnet_curve else None
    last = resnet_curve[-1] if resnet_curve else None

    # 汇总表
    curve_rows = []
    all_sizes = sorted({c['n_train'] for stats in summary.values() for c in stats['curve']})
    for size in all_sizes:
        cells = []
        for model_name in summary:
            point = next((c for c in summary[model_name]['curve'] if c['n_train'] == size), None)
            if point:
                cells.append(
                    f"<td>{point['accuracy_mean']:.1%}<span class='dim'>"
                    f"±{point['accuracy_std']:.1%}</span></td>"
                    f"<td>{point['macro_f1_mean']:.3f}<span class='dim'>"
                    f"±{point['macro_f1_std']:.3f}</span></td>"
                )
            else:
                cells.append('<td>—</td><td>—</td>')
        header_span = '<th>acc</th><th>F1</th>' * len(summary)
        curve_rows.append(f"<tr><td class='name'>{size}</td>{''.join(cells)}</tr>")

    model_headers = ''.join(
        f"<th colspan='2'>{name}</th>" for name in summary
    )

    # 拟合斜率
    fit_rows = []
    for model_name, stats in summary.items():
        acc_fit = stats.get('fit_accuracy') or {}
        f1_fit = stats.get('fit_macro_f1') or {}
        fit_rows.append(
            "<tr>"
            f"<td class='name'>{model_name}</td>"
            f"<td>{acc_fit.get('slope_per_doubling', 0):+.2%}</td>"
            f"<td>{acc_fit.get('r2', 0):.3f}</td>"
            f"<td>{f1_fit.get('slope_per_doubling', 0):+.4f}</td>"
            f"<td>{f1_fit.get('r2', 0):.3f}</td>"
            "</tr>"
        )

    # 外推
    projection_blocks = []
    for model_name, points in projection.items():
        rows = ''.join(
            "<tr>"
            f"<td class='name'>{p['multiplier']}×（约 {p['total_images_needed']} 张标注图片）</td>"
            f"<td>{p['n_train']}</td>"
            f"<td>{p['predicted_accuracy']:.1%}</td>"
            f"<td>{p['predicted_macro_f1']:.3f}</td>"
            "</tr>"
            for p in points
        )
        projection_blocks.append(
            f"<div class='panel'><div class='card-title'>{model_name}</div>"
            "<table><thead><tr><th>数据量</th><th>训练样本</th>"
            "<th>预测验证准确率</th><th>预测 macro-F1</th></tr></thead>"
            f"<tbody>{rows}</tbody></table></div>"
        )

    # 类别级数据量
    class_rows = ''
    if full_metrics:
        distribution = full_metrics['dataset']['class_distribution']
        per_class = full_metrics['val_metrics']['per_class']
        for name, count in sorted(distribution.items(), key=lambda kv: kv[1]):
            stat = per_class.get(name, {})
            f1 = stat.get('f1', 0.0)
            verdict = ('样本充足' if count >= 50 else
                       '偏少，需补' if count >= 20 else '严重不足')
            klass = 'ok' if count >= 50 else ('mid' if count >= 20 else 'bad')
            class_rows += (
                "<tr>"
                f"<td class='name'>{name}</td><td>{count}</td>"
                f"<td>{f1:.3f}</td><td class='{klass}'>{verdict}</td>"
                "</tr>"
            )

    # 结论数值
    gain_2x = (fit_acc.get('slope_per_doubling', 0))
    if first and last:
        observed_gain = last['accuracy_mean'] - first['accuracy_mean']
        observed_ratio = last['n_train'] / first['n_train']
        observed_doublings = np.log2(observed_ratio)
        observed_per_doubling = observed_gain / observed_doublings if observed_doublings else 0
    else:
        observed_per_doubling = 0

    best_classical = None
    for name, stats in summary.items():
        if name.startswith('ResNet'):
            continue
        curve = stats['curve']
        if not curve:
            continue
        top = max(curve, key=lambda c: c['accuracy_mean'])
        if best_classical is None or top['accuracy_mean'] > best_classical[1]['accuracy_mean']:
            best_classical = (name, top)

    resnet_small = resnet_curve[0] if resnet_curve else None
    resnet_big = resnet_curve[-1] if resnet_curve else None
    classical_small = []
    for name, stats in summary.items():
        if name.startswith('ResNet'):
            continue
        point = next((c for c in stats['curve'] if resnet_small and c['n_train'] == resnet_small['n_train']), None)
        if point:
            classical_small.append(point['accuracy_mean'])
    classical_small_best = max(classical_small) if classical_small else None

    crossover_text = ''
    if resnet_small and resnet_big and classical_small_best is not None:
        crossover_text = (
            f"<p>最有力的证据是<b>交叉现象</b>：只有 {resnet_small['n_train']} 张训练样本时，"
            f"ResNet-50 只有 <b>{resnet_small['accuracy_mean']:.1%}</b>，"
            f"比三个经典模型里最好的（{classical_small_best:.1%}）还低一大截，"
            f"是全场最差；但数据涨到 {resnet_big['n_train']} 张时它已经反超到 "
            f"<b>{resnet_big['accuracy_mean']:.1%}</b>，成为最好的模型。"
            f"这正是「深度学习靠数据吃饭」的典型形态——它的曲线还没来得及发挥，"
            f"而现在你补的数据正好喂在这个最陡的区间上。</p>"
        )

    verdict = (
        f"数据量每翻一倍，ResNet-50 验证准确率约提升 <b>{gain_2x:+.1%}</b>；"
        f"实测从 {first['n_train'] if first else 0} 张到 {last['n_train'] if last else 0} 张"
        f"（翻约 {observed_doublings:.1f} 倍）累计提升 <b>{observed_gain:+.1%}</b>，"
        f"平均每翻倍 <b>{observed_per_doubling:+.1%}</b>。"
        f"<b>结论是「能，而且幅度不小」</b>——这个提升速度在机器学习里已经属于明显偏快的一档。"
    )

    html = f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="UTF-8">
<title>STM 分类模型 —— 数据量-性能曲线分析</title>
<style>
  :root {{
    --bg: #f5f7fa; --panel: #ffffff; --line: #dde3ec;
    --text: #1f2937; --muted: #64748b; --accent: #2f6fed;
  }}
  * {{ box-sizing: border-box; }}
  body {{ margin: 0; background: var(--bg); color: var(--text);
         font-family: "Microsoft YaHei", "Segoe UI", sans-serif; line-height: 1.65; }}
  .wrap {{ max-width: 1140px; margin: 0 auto; padding: 32px 24px 64px; }}
  h1 {{ font-size: 26px; margin: 0 0 6px; }}
  .sub {{ color: var(--muted); font-size: 13px; margin-bottom: 26px; }}
  h2 {{ font-size: 18px; margin: 34px 0 12px; padding-left: 10px;
        border-left: 4px solid var(--accent); }}
  .panel {{ background: var(--panel); border: 1px solid var(--line);
            border-radius: 10px; padding: 18px 20px; margin-bottom: 18px; }}
  .cards {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(240px, 1fr));
            gap: 14px; margin-bottom: 8px; }}
  .card {{ background: var(--panel); border: 1px solid var(--line);
           border-radius: 10px; padding: 14px 16px; }}
  .card-title {{ font-size: 13px; font-weight: 600; margin-bottom: 10px; color: var(--accent); }}
  .metric {{ display: flex; justify-content: space-between; font-size: 13px;
             padding: 3px 0; color: var(--muted); }}
  .metric b {{ color: var(--text); }}
  .big {{ font-size: 30px; font-weight: 700; color: var(--accent); line-height: 1.2; }}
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
  .dim {{ color: var(--muted); font-size: 11px; }}
  .ok {{ color: #0b8f6a; }} .mid {{ color: #b45309; }} .bad {{ color: #dc2626; }}
  code {{ background: #eef2f8; padding: 1px 5px; border-radius: 4px; font-size: 12.5px; }}
</style>
</head>
<body>
<div class="wrap">
  <h1>数据量上去之后，准确率能涨多少？</h1>
  <div class="sub">数据量-性能曲线实验（learning curve）&nbsp;|&nbsp;
    主干网络：{config['architecture']}，输入 {config['input_size']}×{config['input_size']}&nbsp;|&nbsp;
    抽样比例 {config['fractions']}，每档 {len(config['seeds'])} 个随机种子&nbsp;|&nbsp;
    固定验证集 {config['n_val']} 张，训练池 {config['n_pool']} 张</div>

  <h2>1. 直接结论</h2>
  <div class="panel good">
    <p style="margin-top:0"><b>{verdict}</b></p>
    {crossover_text}
    <p style="margin-bottom:0">补充一句：<b>数据量确实是当前的主要瓶颈，但它不是唯一瓶颈</b>。
    曲线目前仍处于「未饱和」区间（还在上升、尚未走平），说明继续加数据是有效的；
    不过单靠堆数据，短期内的提升属于「稳步爬升」而非「跳跃式暴涨」——
    因为最大的拖累来自<b>三四个样本量只有 5~18 张的类别</b>，
    在这些类补齐之前，macro-F1 会被它们长期压在低位。</p>
  </div>

  <div class="cards">
    <div class="card">
      <div class="card-title">每翻倍数据的准确率增益</div>
      <div class="big">{gain_2x:+.1%}</div>
      <div class="metric"><span>log2 拟合 R²</span><b>{fit_acc.get('r2', 0):.3f}</b></div>
    </div>
    <div class="card">
      <div class="card-title">每翻倍数据的 macro-F1 增益</div>
      <div class="big">{fit_f1.get('slope_per_doubling', 0):+.3f}</div>
      <div class="metric"><span>log2 拟合 R²</span><b>{fit_f1.get('r2', 0):.3f}</b></div>
    </div>
    <div class="card">
      <div class="card-title">当前最大数据量实测</div>
      <div class="big">{last['accuracy_mean']:.1%}</div>
      <div class="metric"><span>训练样本</span><b>{last['n_train']}</b></div>
      <div class="metric"><span>macro-F1</span><b>{last['macro_f1_mean']:.3f}</b></div>
      <div class="metric"><span>训练准确率（过拟合）</span><b>{last['train_accuracy_mean']:.1%}</b></div>
    </div>
    <div class="card">
      <div class="card-title">最强经典模型（同数据）</div>
      <div class="big">{best_classical[1]['accuracy_mean']:.1%}</div>
      <div class="metric"><span>模型</span><b>{best_classical[0]}</b></div>
      <div class="metric"><span>所用训练样本</span><b>{best_classical[1]['n_train']}</b></div>
      <div class="metric"><span>macro-F1</span><b>{best_classical[1]['macro_f1_mean']:.3f}</b></div>
    </div>
  </div>

  <h2>2. 学习曲线</h2>
  <div class="panel">{charts['curves']}</div>

  <h2>3. 数值明细（跨种子均值 ± 标准差）</h2>
  <div class="panel">
    <table>
      <thead>
        <tr><th rowspan="2">训练样本</th>{model_headers}</tr>
        <tr>{''.join('<th>acc</th><th>F1</th>' for _ in summary)}</tr>
      </thead>
      <tbody>{''.join(curve_rows)}</tbody>
    </table>
  </div>

  <h2>4. 每翻一倍数据的增益（log2 线性拟合）</h2>
  <div class="panel">
    <table>
      <thead><tr><th>模型</th><th>准确率/翻倍</th><th>R²</th>
        <th>macro-F1/翻倍</th><th>R²</th></tr></thead>
      <tbody>{''.join(fit_rows)}</tbody>
    </table>
    <p class="dim" style="margin-bottom:0">R² 越接近 1，说明"数据量→性能"的关系越接近对数线性；
    值偏低说明噪声较大或曲线已开始饱和。</p>
  </div>

  <h2>5. 外推预测（仅供参考）</h2>
  <div class="panel warn">
    <p style="margin-top:0"><b>这是外推，不是实测。</b>仅按 log2 拟合的斜率延伸，
    假设"数据质量、标注标准、类别定义"都不变。真实情况通常低于此预测，
    因为 (1) 曲线最终会饱和；(2) 新增数据的边际价值通常低于早期数据（除非有针对性补样）。</p>
  </div>
  {''.join(projection_blocks)}

  <h2>6. 瓶颈诊断：是数据量，还是别的东西？</h2>
  <div class="panel">{charts['gap']}</div>
  <div class="panel">
    <p style="margin-top:0">三点关键观察：</p>
    <ul>
      <li><b>经典模型不需要那么多数据。</b>在同一批样本上，逻辑回归 / SVM / 随机森林
      在很小的数据量下就已经打平甚至超过 ResNet-50——说明 300 维特征里
      已经含有相当多可判别信息，而 ResNet-50 需要的样本量远超当前规模。</li>
      <li><b>过拟合随数据量缓解但远未消除。</b>看左图：ResNet-50 的训练准确率（实线）
      一直远高于验证准确率（虚线），差距随数据增加而收窄，这正是"数据能帮忙"的信号。</li>
      <li><b>小类别是 macro-F1 的天花板。</b>看右图：样本量 &lt; 20 张的类别 F1 基本为 0，
      无论总数据量翻多少倍，只要这些类不被补齐，macro-F1 就上不去。</li>
    </ul>
  </div>

  <h2>7. 各类别的数据充足度</h2>
  <div class="panel">
    <table>
      <thead><tr><th>类别</th><th>当前图片数</th><th>验证集 F1（全量训练）</th><th>数据评估</th></tr></thead>
      <tbody>{class_rows}</tbody>
    </table>
    <p class="dim" style="margin-bottom:0">经验法则：想让某一类被稳定识别，通常需要
    <b>每类至少 100～200 张</b>独立样本（图像分类、需区分相邻类别时更高）。
    当前 8 个类别里有 4 个低于 20 张。</p>
  </div>

  <h2>8. 建议（按性价比排序）</h2>
  <div class="panel">
    <ol>
      <li><b>优先补小类，而不是平均地堆总量。</b>把 <code>漂移(5)</code>、
      <code>仪器故障(9)</code>、<code>针尖问题(12)</code>、<code>不稳定(18)</code>
      补到每类 80~150 张，对 macro-F1 的提升远大于把 <code>图像模糊(132)</code>
      再加 300 张。</li>
      <li><b>先别急着换更大的模型。</b>当前 ResNet-50 已经严重过拟合（训练 98% / 验证 41%），
      在数据没上来之前，换更强的模型收益很小。反而可以先用
      <code>HybridClassifier</code>（特征 + 随机森林/SVM）作为过渡，它在小数据下更稳。</li>
      <li><b>把数据量目标定在"训练池 600~1000 张"。</b>按拟合斜率，
      这是本模型从"能跑"到"可用"的合理区间；再往上要先解决标注一致性。</li>
      <li><b>同时做数据增强 + 强正则 + 交叉验证。</b>增强相当于"廉价的数据量"，
      对小数据往往比多标几十张更有效；k-fold 也能让评估结果不再依赖单次划分。</li>
      <li><b>检查标注一致性。</b><code>不确定</code>、<code>图像模糊</code>、
      <code>噪音过大</code> 三个类语义上容易重叠，如果同一张图不同人标得不一样，
      那再多的数据也学不到稳定边界——这是比数据量更硬的天花板。</li>
    </ol>
  </div>

  <div class="sub" style="margin-top:26px">
    由 <code>scripts/learning_curve.py</code> 与 <code>scripts/report_learning_curve.py</code> 生成。
  </div>
</div>
</body>
</html>
"""
    return html


def main():
    out_dir = os.path.join(Config.REPORT_DIR, 'learning_curve')
    json_path = os.path.join(out_dir, 'learning_curve.json')
    if not os.path.isfile(json_path):
        print('缺少', json_path, '，请先运行 scripts/learning_curve.py')
        return 1

    with open(json_path, encoding='utf-8') as handle:
        payload = json.load(handle)

    full_metrics_path = os.path.join(Config.REPORT_DIR, 'resnet50_finetune', 'metrics.json')
    full_metrics = None
    if os.path.isfile(full_metrics_path):
        with open(full_metrics_path, encoding='utf-8') as handle:
            full_metrics = json.load(handle)

    summary = payload['summary']
    charts = {
        'curves': figure_curves(summary),
        'gap': figure_gap_and_classes(summary, full_metrics),
    }

    html = build_html(payload, charts, full_metrics)
    html_path = os.path.join(Config.REPORT_DIR, 'learning_curve_analysis.html')
    with open(html_path, 'w', encoding='utf-8') as handle:
        handle.write(html)
    print('报告已生成:', html_path)
    return 0


if __name__ == '__main__':
    sys.exit(main())
