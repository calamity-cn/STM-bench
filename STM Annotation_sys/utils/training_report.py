# utils/training_report.py
"""训练报告生成器：训练成功后自动输出一份自包含 HTML 报告。

内容：训练概览（模式/架构/样本量/最佳验证准确率等）、类别分布、
loss 与准确率曲线（内联 SVG，不依赖 matplotlib——py311 环境没有它）、
分类报告（precision/recall/F1）与混淆矩阵。

产物：
- data/reports/training_report_<时间戳>.html（每次训练一份，可追溯）
- data/reports/training_report_latest.html（最新一份的拷贝，方便固定引用）
- data/reports/training_result_<时间戳>.json（结构化数据，供
  scripts/export_training_report_figures.py 导出论文图）+ _latest 拷贝

报告生成只读训练结果，失败不影响训练本身（调用侧捕获异常即可）。
"""
import json
import os
from datetime import datetime

from config import Config

#: 报告配色（浅色主题，打印友好）
C_TRAIN = '#1976D2'   # 训练集曲线
C_VAL = '#F57C00'     # 验证集曲线
C_GOOD = '#2E7D32'    # 混淆矩阵对角线（正确）
C_HEADER = '#37474F'


def generate_training_report(classifier, stats: dict,
                             out_dir: str = None) -> str:
    """生成训练报告，返回主报告文件路径。

    classifier: 训练完成的分类器（STMClassifierCNN 或 HybridClassifier），
                缺失的部分自动跳过，不抛错。
    stats: TrainingManager.training_stats（n_samples / architecture / binary 等）
    """
    out_dir = out_dir or Config.REPORT_DIR
    os.makedirs(out_dir, exist_ok=True)

    data = _collect(classifier, stats)
    html = _build_html(data)
    json_text = json.dumps(data, ensure_ascii=False, indent=1)

    # %f=微秒：同一秒内连续多次训练（如批量实验）不会互相覆盖
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S_%f')[:-3]
    main_path = os.path.join(out_dir, f'training_report_{timestamp}.html')
    latest_path = os.path.join(out_dir, 'training_report_latest.html')
    json_path = os.path.join(out_dir, f'training_result_{timestamp}.json')
    json_latest_path = os.path.join(out_dir, 'training_result_latest.json')

    for path, content in ((main_path, html), (latest_path, html),
                          (json_path, json_text), (json_latest_path, json_text)):
        with open(path, 'w', encoding='utf-8') as handle:
            handle.write(content)
    return main_path


def json_path_for(html_path: str) -> str:
    """由报告 HTML 路径推导同一次生成的结构化 JSON 路径。

    两者共享时间戳（training_report_<ts>.html / training_result_<ts>.json）；
    文件名不符合该模式时退回 latest 副本。
    """
    base = os.path.basename(html_path)
    if base.startswith('training_report_') and base.endswith('.html'):
        timestamp = base[len('training_report_'):-len('.html')]
        return os.path.join(os.path.dirname(html_path),
                            f'training_result_{timestamp}.json')
    return os.path.join(os.path.dirname(html_path), 'training_result_latest.json')


# ----------------------------------------------------------------------
# 数据组装
# ----------------------------------------------------------------------

def _collect(classifier, stats: dict) -> dict:
    """把分类器属性与 training_stats 归整成报告数据（缺啥跳啥）。"""
    data = {
        'time': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
        'binary': bool(stats.get('binary')),
        'architecture': stats.get('architecture') or '未知',
        'n_samples': stats.get('n_samples'),
        'n_features': stats.get('n_features'),
        'model_type': stats.get('model_type'),
        'history': None,
        'eval': getattr(classifier, 'last_eval', None),
        'class_names': list(getattr(classifier, 'class_names', []) or []),
    }
    history = getattr(classifier, 'training_history', None)
    if history and history.get('accuracy'):
        data['history'] = history
    data['fallback_note'] = getattr(classifier, 'training_fallback_note', None)
    return data


def _mode_label(data: dict) -> str:
    return '二元分类（好图 / 坏图）' if data['binary'] else '多分类（按坏图原因细分）'


# ----------------------------------------------------------------------
# HTML 片段
# ----------------------------------------------------------------------

def _build_html(data: dict) -> str:
    parts = [
        '<!DOCTYPE html><html lang="zh"><head><meta charset="utf-8">',
        '<title>STM 分类模型训练报告</title>',
        '<style>', _CSS, '</style></head><body>',
        '<div class="wrap">',
        _section_header(data),
        _section_overview(data),
        _section_class_distribution(data),
        _section_curves(data),
        _section_classification_report(data),
        _section_confusion_matrix(data),
        _section_notes(data),
        '</div></body></html>',
    ]
    return ''.join(parts)


_CSS = """
body { font-family: "Segoe UI", "Microsoft YaHei", sans-serif;
       background: #F5F6F8; color: #263238; margin: 0; }
.wrap { max-width: 960px; margin: 0 auto; padding: 24px 16px 48px; }
h1 { font-size: 22px; margin: 0 0 4px; color: #263238; }
.sub { color: #78909C; font-size: 13px; margin-bottom: 18px; }
.card { background: #fff; border: 1px solid #E0E4E8; border-radius: 8px;
        padding: 16px 20px; margin-bottom: 16px; }
.card h2 { font-size: 15px; margin: 0 0 12px; color: #37474F;
           border-left: 4px solid #1976D2; padding-left: 10px; }
.ovgrid { display: grid; grid-template-columns: repeat(auto-fit, minmax(140px, 1fr));
          gap: 10px; }
.ovitem { background: #F5F7FA; border-radius: 6px; padding: 10px 12px; }
.ovitem .k { font-size: 12px; color: #78909C; }
.ovitem .v { font-size: 18px; font-weight: 600; color: #263238; margin-top: 2px; }
.ovitem .v.small { font-size: 14px; }
.bar-row { display: flex; align-items: center; margin: 6px 0; }
.bar-name { width: 130px; font-size: 13px; text-align: right;
            padding-right: 10px; flex-shrink: 0; }
.bar-track { flex: 1; background: #ECEFF1; border-radius: 4px; height: 18px;
             position: relative; }
.bar-fill { height: 100%; border-radius: 4px; background: #42A5F5;
            min-width: 2px; }
.bar-count { width: 90px; font-size: 12px; color: #607D8B; padding-left: 8px;
             flex-shrink: 0; }
table { border-collapse: collapse; width: 100%; font-size: 13px; }
th, td { border: 1px solid #E0E4E8; padding: 6px 10px; text-align: center; }
th { background: #ECEFF1; color: #37474F; }
tr.avg td { background: #F5F7FA; font-weight: 600; }
.cm td { min-width: 64px; }
.cm .diag { background: #C8E6C9; font-weight: 700; color: #1B5E20; }
.cm .off { color: #B71C1C; }
.cm .rown { background: #ECEFF1; font-weight: 600; white-space: nowrap; }
.notes li { margin: 4px 0; font-size: 13px; color: #546E7A; }
.foot { color: #90A4AE; font-size: 11px; margin-top: 24px; text-align: center; }
"""


def _section_header(data: dict) -> str:
    return (
        f'<h1>STM 分类模型训练报告</h1>'
        f'<div class="sub">生成时间 {data["time"]}　·　'
        f'{_mode_label(data)}　·　{data["architecture"]}</div>'
    )


def _section_overview(data: dict) -> str:
    ev = data['eval'] or {}
    hist = data['history']
    items = []
    if data['n_samples'] is not None:
        items.append(('训练样本', data['n_samples']))
    if ev.get('n_train') is not None:
        items.append(('训练集 / 验证集', f"{ev['n_train']} / {ev['n_val']}"))
    if ev.get('best_val_acc') is not None:
        items.append(('最佳验证准确率', f"{ev['best_val_acc']:.2%}"))
        if ev.get('best_epoch'):
            items.append(('最佳 epoch', ev['best_epoch']))
    if ev.get('best_balanced_acc') is not None:
        items.append(('最佳平衡准确率（选模型指标）',
                      f"{ev['best_balanced_acc']:.2%}"))
    if ev.get('auc') is not None:
        items.append(('ROC-AUC（随机=0.5）', f"{ev['auc']:.3f}"))
    if ev.get('estimators'):
        items.append(('GBDT 迭代树数', ev['estimators']))
    if ev.get('decision_threshold') is not None:
        items.append(('判定阈值（p(好图)）', f"≥ {ev['decision_threshold']:.2f}"))
    if hist:
        items.append(('实际训练轮数', len(hist['accuracy'])))
    if ev.get('input_size'):
        items.append(('输入尺寸', f"{ev['input_size']}×{ev['input_size']}"))
    if ev.get('batch_size'):
        items.append(('batch size', ev['batch_size']))
    if data['n_features']:
        items.append(('特征维度', data['n_features']))
    if ev.get('device'):
        items.append(('设备', ev['device'].replace('device(type=', '').replace(')', '')))
    if data['class_names']:
        items.append(('类别数', len(data['class_names'])))

    cells = ''.join(
        f'<div class="ovitem"><div class="k">{k}</div>'
        f'<div class="v small">{v}</div></div>'
        if len(str(v)) > 12 else
        f'<div class="ovitem"><div class="k">{k}</div>'
        f'<div class="v">{v}</div></div>'
        for k, v in items
    )
    return f'<div class="card"><h2>训练概览</h2><div class="ovgrid">{cells}</div></div>'


def _section_class_distribution(data: dict) -> str:
    counts = (data['eval'] or {}).get('label_counts')
    if not counts:
        return ''
    total = max(sum(counts.values()), 1)
    rows = []
    for name, count in sorted(counts.items(), key=lambda kv: -kv[1]):
        pct = 100.0 * count / total
        rows.append(
            f'<div class="bar-row"><div class="bar-name">{name}</div>'
            f'<div class="bar-track"><div class="bar-fill" '
            f'style="width:{pct:.1f}%"></div></div>'
            f'<div class="bar-count">{count} 张 · {pct:.1f}%</div></div>'
        )
    return ('<div class="card"><h2>类别分布（训练样本）</h2>'
            + ''.join(rows) + '</div>')


def _svg_line_chart(series: dict, y_max: float = None,
                    y_min: float = 0.0) -> str:
    """series: {名字: (颜色, [每轮数值])} -> 内联 SVG 折线图。"""
    width, height = 860, 240
    ml, mr, mt, mb = 46, 16, 14, 30
    n = max((len(vals) for _, vals in series.values()), default=0)
    if n < 2:
        return ''
    plot_w, plot_h = width - ml - mr, height - mt - mb
    y_max = float(y_max) if y_max is not None else max(
        max(vals) for _, vals in series.values())
    y_max = y_max if y_max > y_min else y_min + 1e-9

    def xy(i, val):
        x = ml + plot_w * i / (n - 1)
        y = mt + plot_h * (1 - (val - y_min) / (y_max - y_min))
        return f'{x:.1f},{y:.1f}'

    grid = []
    for t in range(5):
        frac = t / 4
        y = mt + plot_h * frac
        val = y_max - (y_max - y_min) * frac
        grid.append(
            f'<line x1="{ml}" y1="{y:.1f}" x2="{width - mr}" y2="{y:.1f}" '
            f'stroke="#ECEFF1" stroke-width="1"/>'
            f'<text x="{ml - 6}" y="{y + 4:.1f}" text-anchor="end" '
            f'font-size="11" fill="#90A4AE">{val:.2f}</text>'
        )
    # x 轴刻度（最多 8 个）
    step = max(1, (n - 1) // 7)
    for i in range(0, n, step):
        x = ml + plot_w * i / (n - 1)
        grid.append(
            f'<text x="{x:.1f}" y="{height - 8}" text-anchor="middle" '
            f'font-size="11" fill="#90A4AE">{i + 1}</text>'
        )

    lines, legend = [], []
    lx = ml + 8
    for name, (color, vals) in series.items():
        pts = ' '.join(xy(i, v) for i, v in enumerate(vals))
        lines.append(
            f'<polyline points="{pts}" fill="none" stroke="{color}" '
            f'stroke-width="2"/>'
        )
        legend.append(
            f'<rect x="{lx}" y="{mt - 8}" width="12" height="4" fill="{color}" '
            f'rx="1"/><text x="{lx + 16}" y="{mt - 3}" font-size="11" '
            f'fill="#546E7A">{name}</text>'
        )
        lx += 16 + 11 * len(name) + 18
    return (f'<svg viewBox="0 0 {width} {height}" style="width:100%;height:auto">'
            + ''.join(grid) + ''.join(lines) + ''.join(legend) + '</svg>')


def _section_curves(data: dict) -> str:
    hist = data['history']
    if not hist:
        return ''
    charts = _svg_line_chart({
        '验证损失': (C_VAL, hist.get('val_loss', [])),
        '训练损失': (C_TRAIN, hist.get('loss', [])),
    })
    charts += '<div style="height:12px"></div>'
    charts += _svg_line_chart({
        '验证准确率': (C_VAL, hist.get('val_accuracy', [])),
        '训练准确率': (C_TRAIN, hist.get('accuracy', [])),
    }, y_max=1.0)
    return (f'<div class="card"><h2>训练曲线</h2>{charts}</div>')


def _section_classification_report(data: dict) -> str:
    report = (data['eval'] or {}).get('report')
    if not report:
        return ''
    rows = []
    for name, row in report.items():
        if name == 'accuracy':
            continue
        cls = ' class="avg"' if 'avg' in name else ''
        rows.append(
            f'<tr{cls}><td style="text-align:left">{name}</td>'
            f'<td>{row["precision"]:.2f}</td><td>{row["recall"]:.2f}</td>'
            f'<td>{row["f1-score"]:.2f}</td><td>{int(row["support"])}</td></tr>'
        )
    acc = report.get('accuracy')
    if acc is not None:
        rows.append(
            f'<tr class="avg"><td style="text-align:left">accuracy</td>'
            f'<td colspan="2">{acc:.2%}</td>'
            f'<td></td><td>{int(report.get("macro avg", {}).get("support", 0))}</td></tr>'
        )
    return (
        '<div class="card"><h2>分类报告（验证集）</h2>'
        '<table><tr><th style="text-align:left">类别</th><th>precision</th>'
        '<th>recall</th><th>f1-score</th><th>support</th></tr>'
        + ''.join(rows) + '</table></div>'
    )


def _section_confusion_matrix(data: dict) -> str:
    ev = data['eval'] or {}
    cm = ev.get('confusion_matrix')
    labels = ev.get('cm_labels')
    if not cm or not labels:
        return ''
    header = ''.join(f'<th>{name}</th>' for name in labels)
    rows = []
    for r, name in enumerate(labels):
        row_total = max(sum(cm[r]), 1)
        cells = []
        for c, value in enumerate(cm[r]):
            cls = 'diag' if c == r else 'off'
            pct = 100.0 * value / row_total
            cells.append(
                f'<td class="{cls}">{value}'
                + (f'<br><span style="font-size:10px">{pct:.0f}%</span>'
                   if value else '')
                + '</td>'
            )
        rows.append(
            f'<tr><td class="rown">{name}（真实 {sum(cm[r])}）</td>'
            + ''.join(cells) + '</tr>'
        )
    return (
        '<div class="card"><h2>混淆矩阵（验证集，行 = 真实类别）</h2>'
        f'<table class="cm"><tr><th>真实 \ 预测</th>{header}</tr>'
        + ''.join(rows) + '</table></div>'
    )


def _section_notes(data: dict) -> str:
    ev = data['eval'] or {}
    notes = []
    fallback_note = data.get('fallback_note')
    if fallback_note:
        notes.append(f'⚙️ {fallback_note}')
    if ev.get('cancelled'):
        notes.append('⚠️ 本次训练被手动中止，模型为中止前验证准确率最高的权重。')
    elif ev.get('early_stopped'):
        notes.append(f"早停触发：验证准确率连续 10 轮无提升，实际训练 "
                     f"{ev.get('epochs_run')} / 预设上限轮。")
    if ev.get('class_weighted_loss'):
        weights = ev.get('class_weights') or []
        labels = (ev.get('report') or {}).keys()
        weights_text = ', '.join(
            f'{name}={w}' for name, w in zip(list(labels)[:len(weights)], weights)
        ) if weights else ''
        notes.append('已启用类别加权交叉熵（inverse-frequency 权重）'
                     + (f'：{weights_text}' if weights_text else '。'))
    multipliers = ev.get('class_weight_multipliers') or {}
    if multipliers:
        text = '、'.join(f'{name} ×{float(value):g}'
                        for name, value in multipliers.items())
        notes.append(f'已施加非对称惩罚：{text}'
                     '（把好图误判为坏图的代价显著放大，抑制"全部判坏图"策略）。')
    if ev.get('best_epoch') is not None and ev.get('best_balanced_acc') is not None:
        notes.append('模型选择与早停按平衡准确率（各类召回率平均）而非准确率：'
                     '类别不平衡时全判多数类的 accuracy 虚高，会选到退化模型。')
    if ev.get('auc') is not None:
        notes.append(f'二元后端为 GBDT（HistGradientBoosting，特征向量直接建模）：'
                     f'验证集 ROC-AUC = {ev["auc"]:.3f}（随机 = 0.5）。')
    if ev.get('feature_limit'):
        notes.append(
            f"二元模型只使用前 {int(ev['feature_limit'])} 维特征"
            '（扫描参数 + 44 个手工图像特征），丢弃 256 维分子轮廓形状直方图：'
            '该部分在二元任务上更像噪声，真实数据 10 次交叉验证 AUC 提升约 0.013。')
    if ev.get('decision_threshold') is not None:
        cost = ev.get('good_miss_cost')
        bad_cost = ev.get('bad_as_good_cost')
        floor = ev.get('min_good_recall')
        detail = []
        if cost:
            detail.append(f'好图误判为坏图的代价按 ×{float(cost):g} 计')
        if bad_cost and float(bad_cost) != 1.0:
            detail.append(f'坏图误判为好图的代价按 ×{float(bad_cost):g} 计')
        if floor:
            detail.append(f'并约束好图召回不低于 {float(floor):.0%}，'
                          f'避免为压低"坏图判好"而大量漏掉好图')
        notes.append(
            f"二元判定阈值已在验证集上做代价敏感校准：p(好图片) ≥ "
            f"{ev['decision_threshold']:.2f} 判为好图"
            + (f"（{'；'.join(detail)}）。" if detail else "。"))
    if data['binary']:
        notes.append('二元口径：所有坏图原因合并为单一「坏图片」，'
                     '不确定 / 无用图像 / 未标注不参与训练；'
                     '模型文件与多分类相互独立。')
    ratio = ev.get('binary_train_bad_ratio')
    if ratio:
        notes.append(f'训练集对坏图做了欠采样（最多保留好图的 {float(ratio):g} 倍），'
                     '验证集保持原始分布、未做采样，评估不受影响。')
    if not notes:
        return ''
    return ('<div class="card"><h2>备注</h2><ul class="notes">'
            + ''.join(f'<li>{n}</li>' for n in notes) + '</ul></div>')
