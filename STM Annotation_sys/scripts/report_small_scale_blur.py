# -*- coding: utf-8 -*-
"""生成小比例图模糊放宽策略的验证报告（HTML）。"""
import json, os, sys, math, html
import numpy as np

PROJ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJ)
from utils.feature_extractor import FeatureExtractor as FE

DUMP = os.path.join(PROJ, 'data', 'reports', '_dump')
BLUR = '图像模糊'


def load_metrics(tag):
    p = os.path.join(PROJ, 'data', 'reports', tag, 'metrics.json')
    return json.load(open(p, encoding='utf-8')) if os.path.isfile(p) else None


def feature_rows():
    a = np.load(os.path.join(DUMP, 'features_v15.npz'), allow_pickle=True)
    b = np.load(os.path.join(DUMP, 'features_v16.npz'), allow_pickle=True)
    sc = a['scales']
    rows = []
    for s in sorted({float(v) for v in sc if math.isfinite(v)}, reverse=True):
        m = sc == s
        rows.append(dict(scale=s, n=int(m.sum()),
                         exp15=float(np.median(a['X'][m, 14])),
                         exp16=float(np.median(b['X'][m, 14])),
                         res15=float(np.median(a['X'][m, 15])),
                         res16=float(np.median(b['X'][m, 15])),
                         relief=float(np.median(b['X'][m, 16]))))
    return rows


def pct(x):
    return f'{x:.1%}'


def main():
    ab = json.load(open(os.path.join(DUMP, 'ab_scale.json'), encoding='utf-8'))
    frows = feature_rows()
    m16 = load_metrics('resnet50_smallscale_v16')
    m15 = load_metrics('resnet50_blurv15_final')
    A, B, C = ab['A_v15_baseline'], ab['B_v16_relief_on'], ab['C_v16_relief_off']
    sweep = ab['_sweep']

    curve = [(s, FE.base_blur_for_scale(s), FE.expected_blur_for_scale(s),
              FE.small_scale_blur_relief(s))
             for s in [100, 50, 20, 10, 8, 6, 5, 4, 3.5, 3, 2, 1, 0.5, 0.2, 0.1]]

    conf = {'A_v15_baseline': 'A｜改动前：v15 模型 + v15 特征',
            'C_v16_relief_off': 'C｜v16 重训，关闭预测期放宽',
            'B_v16_relief_on': 'B｜v16 重训 + 预测期放宽（当前默认）'}
    grp = [('small_lt10', '小比例图 &lt;10nm'), ('large_ge10', '大比例图 ≥10nm'),
           ('all', '全部 405 张')]

    rows = []
    for g, gname in grp:
        for tag in ['A_v15_baseline', 'C_v16_relief_off', 'B_v16_relief_on']:
            e = ab[tag][g]
            fp = f"{e['fp_blur']}/{e['n_non_blur']}（{pct(e['fp_blur_rate'])}）"
            fu = f"{e['fp_unsure']}（{pct(e['fp_unsure_rate'])}）"
            rb = f"{e['recall_blur']}/{e['n_blur']}（{pct(e['recall_blur_rate'])}）"
            rows.append(f"<tr><td>{gname}</td><td>{conf[tag]}</td><td>{e['n']}</td>"
                        f"<td>{pct(e['accuracy'])}</td><td>{fp}</td><td>{fu}</td>"
                        f"<td>{rb}</td><td>{e['missed_as_good']}</td></tr>")

    sweep_rows = []
    for key, v in sorted(sweep.items(), key=lambda kv: (kv[1]['threshold_at_5nm'],
                                                        kv[1]['gain'])):
        current = ' ←当前默认' if (abs(v['base'] - 0.60) < 1e-9
                                 and abs(v['gain'] - 0.15) < 1e-9) else ''
        sweep_rows.append(
            f"<tr><td>{v['threshold_at_5nm']:.3f}</td><td>{v['base']:.2f}</td>"
            f"<td>{v['gain']:.2f}</td>"
            f"<td>{v['fp_blur']}/{v['n_non_blur']}</td>"
            f"<td>{v['fp_unsure']}/{v['n_non_blur']}</td>"
            f"<td>{v['recall_blur']}/{v['n_blur']}</td>"
            f"<td>{pct(v['accuracy'])}{current}</td></tr>")

    def detail_rows():
        base = {d['name']: d for d in A['small_scale_detail']}
        out = []
        for d in B['small_scale_detail']:
            old = base[d['name']]
            if old['pred'] == d['pred']:
                continue
            cls = 'neg-soft' if (d['truth'] == BLUR and d['pred'] != BLUR) else 'pos'
            out.append(f"<tr class='{cls}'><td class='fn'>{html.escape(d['name'])}</td>"
                       f"<td>{d['scale']:g}</td><td>{d['truth']}</td>"
                       f"<td>{old['pred']}</td><td><b>{d['pred']}</b></td>"
                       f"<td>{d['conf']:.2f}</td></tr>")
        return '\n'.join(out)

    def train_row(m, name):
        tr, va = m['train_metrics'], m['val_metrics']
        return (f"<tr><td>{name}</td><td>{m['dataset']['n_features']}</td>"
                f"<td>{pct(tr['accuracy'])}</td><td>{pct(va['accuracy'])}</td>"
                f"<td>{va['macro_f1']:.3f}</td><td>{va['weighted_f1']:.3f}</td>"
                f"<td>{m['training']['elapsed_seconds']:.0f}s</td></tr>")

    eA, eB, eC = A['small_lt10'], B['small_lt10'], C['small_lt10']

    doc = f"""<!DOCTYPE html>
<html lang="zh-CN"><head><meta charset="utf-8">
<title>小比例图（&lt;10nm）模糊判定放宽 —— 残差方程修订验证</title>
<style>
  :root {{ --ink:#1a1c1e; --muted:#5b6470; --line:#e3e7ec; --bg:#f7f9fb;
           --card:#fff; --accent:#1f6feb; --pos:#0b8a4b; --neg:#c0392b; }}
  * {{ box-sizing:border-box; }}
  body {{ margin:0; padding:32px 24px 64px; background:var(--bg); color:var(--ink);
         font:15px/1.75 "Segoe UI","Microsoft YaHei",system-ui,sans-serif; }}
  .wrap {{ max-width:1120px; margin:0 auto; }}
  h1 {{ font-size:25px; margin:0 0 6px; }}
  h2 {{ font-size:19px; margin:38px 0 12px; padding-left:10px;
        border-left:4px solid var(--accent); }}
  h3 {{ font-size:15.5px; margin:22px 0 8px; color:var(--muted); }}
  .sub {{ color:var(--muted); font-size:13.5px; }}
  .card {{ background:var(--card); border:1px solid var(--line); border-radius:10px;
           padding:16px 20px; margin:14px 0; }}
  table {{ border-collapse:collapse; width:100%; font-size:13.5px; }}
  th, td {{ border-bottom:1px solid var(--line); padding:7px 9px; text-align:left;
            vertical-align:top; }}
  th {{ background:#eef2f7; font-weight:600; white-space:nowrap; }}
  tr:last-child td {{ border-bottom:none; }}
  td.fn {{ font-family:Consolas,monospace; font-size:12.5px; word-break:break-all; }}
  .pos {{ color:var(--pos); }} .neg {{ color:var(--neg); }}
  .neg-soft {{ color:#a05300; }}
  code {{ background:#eef2f7; padding:1.5px 5px; border-radius:4px;
          font-family:Consolas,monospace; font-size:12.5px; }}
  pre {{ background:#0f172a; color:#e2e8f0; padding:14px 16px; border-radius:8px;
         overflow:auto; font-size:12.5px; line-height:1.65; }}
  ul {{ margin:8px 0 8px 4px; padding-left:20px; }}
  .kpi {{ display:flex; gap:14px; flex-wrap:wrap; }}
  .kpi div {{ flex:1 1 200px; background:#fff; border:1px solid var(--line);
              border-radius:10px; padding:12px 14px; }}
  .kpi b {{ display:block; font-size:21px; margin-bottom:2px; }}
  .kpi span {{ color:var(--muted); font-size:12.5px; line-height:1.5; }}
  .note {{ background:#fff8e6; border:1px solid #f0dfae; border-radius:8px;
           padding:12px 16px; font-size:13.5px; }}
  .ok {{ background:#eefaf1; border:1px solid #b7e2c6; border-radius:8px;
         padding:12px 16px; font-size:13.5px; }}
</style></head><body><div class="wrap">

<h1>小比例图（比例尺 &lt; 10nm）模糊判定放宽 —— 残差方程修订验证</h1>
<div class="sub">STM 图像自动分类标注系统 · 特征 schema 15 → 16 · 405 张已标注图片实测评比 · 2026-09-15</div>

<div class="kpi" style="margin-top:16px">
  <div><b>{pct(eA['fp_blur_rate'])} → {pct(eB['fp_blur_rate'])}</b>
       <span>小比例图「非模糊被误判为图像模糊」<br>A 改动前 → B 改动后</span></div>
  <div><b>×1.58</b><span>5nm 处模糊门槛放宽倍数<br>&lt;3.5nm 饱和于 ×2.22</span></div>
  <div><b>{pct(eB['recall_blur_rate'])}</b>
       <span>小比例图「真实模糊」召回率<br>改动前为 {pct(eA['recall_blur_rate'])}（代价项）</span></div>
  <div><b>0</b><span>大比例图（≥10nm）特征与判定改动量<br>（7nm 以上完全不动）</span></div>
</div>

<h2>一、规则：残差方程改为两段式</h2>
<div class="card">
<p>规定：<b>显示比例尺 &lt; 10nm 的图一律视为「小比例图」</b>，其模糊判定按放宽倍数
<code>relief</code> 放松。方程以 10nm 为分界点，两段在分界处连续：</p>
<pre>base(s)     = 0.018816 * log10(s) + 0.104570            # 大比例段基准线（原有拟合）

s >= 10nm:  expected(s) = base(s)
s <  10nm:  expected(s) = clamp( base(s) - 0.018816*(8-1)*(log10(10) - log10(s)),
                                 0.45*base(10),  base(10) )

残差      blur_scale_residual = blur_score - expected(s)
放宽倍数   relief(s) = base(10) / expected(s)  ∈ [1.0, 1/0.45 ≈ 2.22]

预测期末级门槛（Config 可调）：
  relief>1 且 P(图像模糊) < min(0.60 + 0.15*(relief-1), 0.90)
  → 把"图像模糊"的概率压到第二名之下，判定落到第二名类别</pre>
<p><b>为什么放宽残差方程：</b><code>blur_score</code> 是拉普拉斯型高频能量统计量，越小越「显糊」。
比例尺越小（放大倍率越高），针尖卷积与像素平均使高频能量天然更低，同物理清晰度的图也会偏「显糊」。
把 <code>expected</code> 按比例尺往下调，等价于「小比例图的模糊门槛更低」——同样的
<code>blur_score</code> 得到更大的残差。<b>≥10nm 完全不动</b>，不影响既有行为。</p>
</div>

<h3>换挡曲线</h3>
<div class="card"><table>
<tr><th>比例尺 (nm)</th><th>基准线 base</th><th>新 expected</th><th>放宽倍数 relief</th><th>相对基准线变化</th></tr>
{''.join(f"<tr><td>{s:g}</td><td>{b:.4f}</td><td>{e:.4f}</td><td>{r:.3f}</td>"
         f"<td class=\"{'neg' if e < b - 1e-9 else ''}\">{e-b:+.4f}</td></tr>"
         for s, b, e, r in curve)}
</table></div>

<h2>二、特征层实测</h2>
<div class="card"><table>
<tr><th>比例尺 (nm)</th><th>样本数</th><th>expected（旧）</th><th>expected（新）</th>
    <th>relief</th><th>残差中位数（旧）</th><th>残差中位数（新）</th><th>残差抬升</th></tr>
{''.join(f"<tr><td>{r['scale']:g}</td><td>{r['n']}</td><td>{r['exp15']:.4f}</td>"
         f"<td>{r['exp16']:.4f}</td><td>{r['relief']:.3f}</td>"
         f"<td>{r['res15']:+.4f}</td><td>{r['res16']:+.4f}</td>"
         f"<td class=\"pos\">{r['res16']-r['res15']:+.4f}</td></tr>"
         for r in frows)}
</table>
<p class="sub" style="margin:10px 0 0">读数：5nm 档残差中位数由
<b>{next(r['res15'] for r in frows if r['scale']==5):+.4f}</b> 抬到
<b>{next(r['res16'] for r in frows if r['scale']==5):+.4f}</b>，小比例图不再被系统性判为
「比同档正常水平更糊」；≥10nm 各档数值一字未动（改动量 = 0）。</p>
</div>

<h2>三、决策层对照（405 张标注图）</h2>
<div class="card">
<p class="sub" style="margin-top:0">A = 改动前的部署模型；C = 用新方程重训、关闭预测期放宽（只考察「新方程 + 重训」）；
B = 新方程 + 预测期放宽（当前默认）。<b>误判模糊／不确定越低越好，模糊召回越高越好。</b></p>
<table>
<tr><th>分档</th><th>配置</th><th>n</th><th>档内准确率</th><th>非模糊→误判【图像模糊】</th>
    <th>非模糊→误判【不确定】</th><th>真实模糊→正确【图像模糊】</th><th>漏判为【好图片】</th></tr>
{''.join(rows)}
</table>
</div>

<div class="ok">
<b>怎么读这张表：</b>
<ul>
<li><b>小比例图上的「太严苛」主要来自模型本身，其次才是判据。</b>A 基线已有
{eA['fp_blur']}/{eA['n_non_blur']}（{pct(eA['fp_blur_rate'])}）非模糊小比例图被误判为模糊；
换成新方程重训（C）后反而升到 {eC['fp_blur']}/{eC['n_non_blur']}（{pct(eC['fp_blur_rate'])}）——
说明 <b>&lt;10nm 档样本只有 {eA['n']} 张、类间分离度本就弱，重训方差很大</b>，单靠改方程不足以解决。</li>
<li><b>预测期放宽门（B）把小比例图的误判模糊压到 {eB['fp_blur']}/{eB['n_non_blur']}
（{pct(eB['fp_blur_rate'])}）</b>，比改动前低，也比 C 低得多；代价是真实模糊召回从
{pct(eA['recall_blur_rate'])} 降到 {pct(eB['recall_blur_rate'])}（
{eB['recall_blur']}/{eB['n_blur']}）。这正是「放宽」的必然代价：<b>小比例档上模糊与非模糊的概率区间是交错的</b>，
任何门槛都只能在这两者间换。</li>
<li>大比例图（≥10nm，{ab['B_v16_relief_on']['large_ge10']['n']} 张）不受放宽门影响，
其变化只来自重训本身。</li>
</ul>
</div>

<h3>门槛扫描：小比例图上「误判模糊 vs 模糊召回」的权衡</h3>
<div class="card">
<p class="sub" style="margin-top:0">门槛 = min(MIN_CONFIDENCE + GAIN×(relief−1), 0.90)，表内按 5nm 处的门槛值升序排列。
当前默认取 0.60/0.15（5nm 门槛 0.687），是「误判模糊已明显下降、召回尚未塌陷」的实测折中点。
<b>想要更多真实模糊被保住 → 把 MIN_CONFIDENCE/GAIN 调小；想要更少误判 → 调大。</b></p>
<table>
<tr><th>门槛@5nm</th><th>MIN_CONFIDENCE</th><th>GAIN</th><th>误判模糊</th>
    <th>误判不确定</th><th>模糊召回</th><th>档内准确率</th></tr>
{''.join(sweep_rows)}
</table>
</div>

<h3>小比例图判定发生变化的样本（A → B）</h3>
<div class="card"><table>
<tr><th>文件名</th><th>比例尺(nm)</th><th>人工标注</th><th>A 判定</th><th>B 判定</th><th>置信度</th></tr>
{detail_rows()}
</table>
<p class="sub" style="margin:10px 0 0">橙色行 = 真实模糊但 B 不再判为模糊（放宽的代价）；绿色行 = 判定被纠正。</p>
</div>

<h3>训练轮对照（同超参、同随机种子）</h3>
<div class="card"><table>
<tr><th>模型</th><th>特征维度</th><th>训练准确率</th><th>验证准确率</th><th>验证 macro-F1</th>
    <th>验证 weighted-F1</th><th>耗时</th></tr>
{train_row(m15, 'v15（改动前）')}
{train_row(m16, 'v16（两段式残差方程）')}
</table>
<p class="sub" style="margin:10px 0 0">留出验证集上 v16 的准确率反而更高（{pct(m15['val_metrics']['accuracy'])} →
{pct(m16['val_metrics']['accuracy'])}），但小比例档的表现如上一节所示并未同步改善——
长尾类别与 57 张小比例样本的量级下，这些差异都在噪声范围内。</p>
</div>

<h2>四、可调旋钮 / 回滚</h2>
<div class="card">
<ul>
<li><code>FeatureExtractor.SMALL_SCALE_THRESHOLD_NM = 10.0</code> —— 小比例图分界（本文件即按此规定）。</li>
<li><code>FeatureExtractor.SMALL_SCALE_SLOPE_GAIN = 8.0</code> —— 小比例段斜率放大倍数，调大 = 方程层面更松。</li>
<li><code>FeatureExtractor.SMALL_SCALE_MIN_RATIO = 0.45</code> —— expected 最低比例，即放宽上限 ≈2.22 倍。</li>
<li><code>Config.SMALL_SCALE_BLUR_RELIEF_ENABLED</code> —— 预测期放宽门总开关（<code>False</code> 即回到 C 配置）。</li>
<li><code>Config.SMALL_SCALE_BLUR_MIN_CONFIDENCE</code> / <code>..._CONFIDENCE_GAIN</code> /
    <code>..._MAX_CONFIDENCE</code> —— 放宽门的位置与斜率，参照上面的扫描表挑。</li>
<li><b>回滚</b>：<code>models/saved_models/backup_resnet50_v15/</code> 存有改动前的 v15 模型与元数据。
拷回上级目录后，还需把 <code>stm_classifier.py</code> / <code>feature_extractor.py</code> 里的
schema 版本号一并改回 15（否则加载会被版本校验拒绝）。</li>
</ul>
</div>

<h2>五、顺带发现的问题（未在本次改动）</h2>
<div class="note">
<ul>
<li><b><code>blur_region_ratio</code> 已饱和、基本不携带信息。</b>其门槛是
<code>0.55 × 区域梯度75分位</code>，而 16 个区域得分分布很紧，导致 405 张图里该特征中位数恒为 0
（所有区域都被判「清晰」）。建议后续把区域判据改为基于中位数/低分位。</li>
<li><b><code>blur_score</code> 对「纯低分辨率模糊」信号很弱</b>（实测 AUC ≈0.54，主要响应噪点），
这是本次只能在<i>残差方程 + 判定门槛</i>层面做策略性放宽，而无法靠调 <code>blur_score</code> 阈值解决的原因。</li>
<li><b>&lt;10nm 档标注量仅 57 张（其中真实模糊 26 张）</b>，是当前所有小比例结论的统计瓶颈。
要把放宽做得更准，最有效的投入是给小比例图补标注，而不是继续调阈值。</li>
</ul>
</div>

</div></body></html>
"""
    out = os.path.join(PROJ, 'data', 'reports', 'small_scale_blur_relief.html')
    with open(out, 'w', encoding='utf-8') as f:
        f.write(doc)
    print('已写入', out)


if __name__ == '__main__':
    main()
