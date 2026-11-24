# scripts/feature_label_correlation.py
# 33 维特征 × 好图标签 的初步相关性分析
# 用法:
#   python scripts/feature_label_correlation.py           # 提取(有缓存则跳过) + 分析
#   python scripts/feature_label_correlation.py --reextract  # 强制重新提取
import os
import sys
import json
import math
import time
import csv

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ANN_DIR = os.path.join(BASE, 'data', 'annotations')
IMG_DIR = os.path.join(BASE, 'data', 'images')
JSON_DIR = os.path.join(BASE, 'data', 'json')
META_2021 = os.path.join(BASE, 'data', 'csv', 'sxm_z_metadata_2021.json')
META_2023 = os.path.join(BASE, 'data', 'csv', 'sxm_z_metadata_2023.json')
CACHE_CSV = os.path.join(BASE, 'data', 'reports', 'feature_label_matrix.csv')

GOOD_LABEL = '好图片'
EXCLUDE_LABELS = {'不确定', '无用图像'}

# 用户指定的 33 维特征（与标注界面显示一致）
SXM_PARAMS = ['scan_pixels', 'scan_range_x', 'scan_range_y', 'bias',
              'acq_time', 'set_point_current']
IMAGE_FEATURES = [
    'image_mean', 'uniformity_score', 'vertical_periodicity',
    'blur_scale_residual', 'blur_scale_relief',
    'drift_score', 'clear_region_ratio', 'blur_region_ratio',
    'dark_stripe_density', 'dark_stripe_frequency',
    'blue_background_fraction',
    'non_blue_line_density', 'non_blue_line_frequency',
    'row_color_jump_score', 'row_color_discontinuity', 'row_color_continuity',
    'adjacent_segment_jump_score', 'adjacent_segment_discontinuity',
    'adjacent_segment_continuity',
    'tip_horizontal_directionality', 'tip_horizontal_streak_score',
    'tip_stretched_region_ratio',
    'molecular_contour_clear_ratio', 'molecular_contour_coverage',
    'high_frequency_noise_score', 'noise_texture_density',
    'noise_horizontal_repeatability',
]
FEATURES_33 = SXM_PARAMS + IMAGE_FEATURES


def build_image_index():
    index = {}
    for root, _dirs, files in os.walk(IMG_DIR):
        for f in files:
            if f.lower().endswith('.png'):
                index[f] = os.path.join(root, f)
    return index


def build_json_index():
    """data/json 顶层 + 归档子目录（与图片树同构）全部收录。"""
    index = {}
    for root, _dirs, files in os.walk(JSON_DIR):
        for f in files:
            if f.endswith('.json') and not f.endswith('.png.json'):
                index[f] = os.path.join(root, f)
    return index


def load_params_for(name, meta21, json_index):
    """name: 图片全名(带 _Z.png)。返回 (params_dict, year)

    ⚠️ json 文件名 = 图片 stem 去掉结尾 `_Z`（与 image_organizer 同规则）。
    """
    year = name[:4]
    stem = name[:-4]
    if stem.endswith('_Z'):
        stem = stem[:-2]
    jpath = json_index.get(stem + '.json')
    if jpath:
        with open(jpath, encoding='utf-8') as f:
            return json.load(f).get('parameters', {}), year
    # 兜底：无 json 时从 csv 元数据补几何参数（无 bias/acq_time/setpoint）
    m = meta21.get(name[:-4] + '.csv')
    if m is None:
        return None, year
    return {
        'SCAN_PIXELS': str(m.get('image_width_px', 256)),
        'SCAN_RANGE': '%s %s' % (m.get('scan_width_m', 0), m.get('scan_height_m', 0)),
    }, year


def extract_all(force=False):
    if os.path.isfile(CACHE_CSV) and not force:
        print('cache hit:', CACHE_CSV)
        return
    from utils.feature_extractor import FeatureExtractor
    with open(META_2021, encoding='utf-8') as f:
        meta21 = json.load(f)
    imgs = build_image_index()
    anns = sorted(f for f in os.listdir(ANN_DIR) if f.endswith('.json'))
    fe = FeatureExtractor()
    json_index = build_json_index()
    print('json index:', len(json_index), 'entries')
    rows, t0, n_ok = [], time.time(), 0
    for i, af in enumerate(anns):
        with open(os.path.join(ANN_DIR, af), encoding='utf-8-sig') as f:
            a = json.load(f)
        label = (a.get('label') or '').strip()
        if label in EXCLUDE_LABELS or label not in (GOOD_LABEL,) and not a.get('bad_categories'):
            # 非 good 且无具体坏图类别 → 跳过（uncategorized 等）
            if label != GOOD_LABEL:
                continue
        name = a.get('image') or af[:-5]
        path = imgs.get(name)
        if path is None:
            continue
        is_good = 1 if label == GOOD_LABEL else 0
        params, year = load_params_for(name, meta21, json_index)
        have_params = params is not None
        # ⚠️ extract_features 期望完整 json_data（内部取 ['parameters']）
        vec = fe.extract_features({'parameters': params} if params else {}, path)
        if vec is None:
            continue
        d = dict(zip(fe.feature_names, vec))
        row = {'image': name, 'year': year, 'is_good': is_good}
        for k in FEATURES_33:
            v = d.get(k)
            # 无真实参数 json 时，采集参数的默认值是假值 → 置空
            if k in SXM_PARAMS and not have_params:
                v = None
            row[k] = '' if v is None else repr(float(v))
        rows.append(row)
        n_ok += 1
        if (i + 1) % 500 == 0:
            print('  %d/%d  %.0fs' % (i + 1, len(anns), time.time() - t0), flush=True)
    os.makedirs(os.path.dirname(CACHE_CSV), exist_ok=True)
    with open(CACHE_CSV, 'w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=['image', 'year', 'is_good'] + FEATURES_33)
        w.writeheader()
        w.writerows(rows)
    print('extracted %d rows in %.0fs -> %s' % (n_ok, time.time() - t0, CACHE_CSV))


def auc_rank(g, b):
    """Mann-Whitney AUC（含并列取平均秩），无需 scipy。"""
    import numpy as np
    x = np.concatenate([g, b])
    order = np.argsort(x, kind='mergesort')
    xs = x[order]
    ranks = np.empty(len(x), float)
    i = 0
    while i < len(xs):
        j = i
        while j + 1 < len(xs) and xs[j + 1] == xs[i]:
            j += 1
        ranks[order[i:j + 1]] = (i + j) / 2.0 + 1.0
        i = j + 1
    n1, n0 = len(g), len(b)
    r_sum = ranks[:n1].sum()
    return (r_sum - n1 * (n1 + 1) / 2.0) / (n1 * n0)


def p_from_r(r, n):
    """大样本 t 检验 p 值（正态近似，n>5000 足够准）。"""
    import math
    if n <= 2 or abs(r) >= 1:
        return math.nan
    t = r * math.sqrt((n - 2) / (1 - r * r))
    # 双侧 p，正态近似
    z = t
    return 2.0 * 0.5 * math.erfc(abs(z) / math.sqrt(2))


def tercile_good_rates(x, y):
    """低/中/高三分位桶的好图率。"""
    import numpy as np
    q1, q2 = np.percentile(x, [33.3, 66.7])
    lo = y[x <= q1].mean() if (x <= q1).any() else math.nan
    mid = y[(x > q1) & (x <= q2)].mean() if ((x > q1) & (x <= q2)).any() else math.nan
    hi = y[x > q2].mean() if (x > q2).any() else math.nan
    return lo, mid, hi


def analyze():
    import numpy as np
    rows = []
    with open(CACHE_CSV, encoding='utf-8') as f:
        for r in csv.DictReader(f):
            rows.append(r)
    y = np.array([int(r['is_good']) for r in rows])
    year = np.array([r['year'] for r in rows])
    n_good, n_bad = int(y.sum()), int((1 - y).sum())
    print('samples: total %d  good %d  bad %d' % (len(y), n_good, n_bad))

    try:
        from scipy import stats
        HAVE_SCIPY = True
    except ImportError:
        HAVE_SCIPY = False
        print('scipy missing -> p-values / Mann-Whitney skipped')

    def col(name, mask=None):
        m = mask if mask is not None else np.ones(len(rows), bool)
        vals = []
        for i in np.flatnonzero(m):
            s = rows[i][name]
            vals.append(float(s) if s != '' else math.nan)
        return np.array(vals)

    results = []
    for feat in FEATURES_33:
        # 掩码 = 该特征有真实值的行（采集参数来自 json，缺失即为空）
        mask = np.array([rows[i][feat] != '' for i in range(len(rows))], bool)
        x = col(feat, mask)
        yy = y[mask]
        ok = np.isfinite(x)
        x, yy = x[ok], yy[ok]
        if len(x) < 30 or yy.min() == yy.max() or np.std(x) == 0:
            results.append((feat, len(x), math.nan, math.nan, math.nan,
                            (math.nan,) * 3))
            continue
        # point-biserial == Pearson(x, y)
        r = float(np.corrcoef(x, yy)[0, 1])
        g, b = x[yy == 1], x[yy == 0]
        auc = auc_rank(g, b) if len(g) and len(b) else math.nan
        p = p_from_r(r, len(x))
        ter = tercile_good_rates(x, yy)
        results.append((feat, len(x), r, p, auc, ter))

    base = y.mean()
    print('\nbase good rate = %.2f%%' % (base * 100))
    print('\n%-34s %6s %8s %10s %8s %8s %8s %8s'
          % ('feature', 'n', 'r_pb', 'p', 'AUC', 'g@lo%', 'g@mid%', 'g@hi%'))
    out = []
    for feat, n, r, p, auc, ter in results:
        if math.isnan(r):
            print('%-34s %6d %8s %10s %8s' % (feat, n, '-', '-', '-'))
            continue
        out.append({'feat': feat, 'n': n, 'r': r, 'p': p, 'auc': auc, 'ter': ter})
        print('%-34s %6d %8.4f %10.1e %8.4f %8.2f %8.2f %8.2f'
              % (feat, n, r, p, auc, ter[0] * 100, ter[1] * 100, ter[2] * 100))

    out.sort(key=lambda d: -abs(d['r']))
    print('\n=== sorted by |point-biserial r| ===')
    for d in out:
        print('%-34s r=%+.4f  AUC=%.4f  p=%.1e  n=%d'
              % (d['feat'], d['r'], d['auc'], d['p'], d['n']))

    rep = os.path.join(BASE, 'data', 'reports', 'feature_label_correlation.txt')
    with open(rep, 'w', encoding='utf-8') as f:
        f.write('33-dim feature vs good-label correlation (good=1 / bad=0)\n')
        f.write('samples: %d (good %d, bad %d); acquisition params from per-image json\n'
                % (len(y), n_good, n_bad))
        f.write('base good rate = %.2f%%\n\n' % (base * 100))
        f.write('%-34s %7s %9s %11s %8s %8s %8s %8s\n'
                % ('feature', 'n', 'r_pb', 'p', 'AUC', 'g@lo%', 'g@mid%', 'g@hi%'))
        for d in out:
            t = d['ter']
            f.write('%-34s %7d %+9.4f %11.1e %8.4f %8.2f %8.2f %8.2f\n'
                    % (d['feat'], d['n'], d['r'], d['p'], d['auc'],
                       t[0] * 100, t[1] * 100, t[2] * 100))
    print('\nreport ->', rep)


if __name__ == '__main__':
    extract_all(force='--reextract' in sys.argv)
    analyze()
