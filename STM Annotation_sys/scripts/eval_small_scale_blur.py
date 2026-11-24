# -*- coding: utf-8 -*-
"""小比例图模糊放宽策略 A/B/C 对照 + 门槛扫描。

A = v15 模型 + v15 特征（改动前基线）
B = v16 模型 + v16 特征 + 预测期放宽（当前 Config 默认）
C = v16 模型 + v16 特征，关闭预测期放宽（只看残差方程 + 重训的效果）
S = 在 v16 模型上扫描放宽门槛参数，给出 FP/召回 权衡曲线

输出 data/reports/_dump/ab_scale.json 与控制台表格。
"""
import json, os, sys, shutil, pickle, math
import numpy as np

PROJ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJ)
from config import Config
from models.stm_classifier import STMClassifierCNN

DUMP = os.path.join(PROJ, 'data', 'reports', '_dump')
BLUR, UNSURE, GOOD = '图像模糊', '不确定', '好图片'
SWEEP_KEYS = ['SMALL_SCALE_BLUR_RELIEF_ENABLED', 'SMALL_SCALE_BLUR_MIN_CONFIDENCE',
              'SMALL_SCALE_BLUR_CONFIDENCE_GAIN', 'SMALL_SCALE_BLUR_MAX_CONFIDENCE']


def prepare_v15_model():
    src = os.path.join(PROJ, 'models', 'saved_models', 'backup_resnet50_v15')
    dst = os.path.join(DUMP, 'v15model')
    os.makedirs(dst, exist_ok=True)
    shutil.copy2(os.path.join(src, 'stm_classifier.pth'),
                 os.path.join(dst, 'stm_classifier.pth'))
    md = pickle.load(open(os.path.join(src, 'stm_classifier_metadata.pkl'), 'rb'))
    md['feature_schema_version'] = 16          # 仅此处绕过版本检查
    pickle.dump(md, open(os.path.join(dst, 'stm_classifier_metadata.pkl'), 'wb'))
    return os.path.join(dst, 'stm_classifier')


def breakdown(truth, pred, scales):
    out = {}
    groups = {'small_lt10': scales < 10.0, 'small_le5': scales <= 5.0,
              'large_ge10': scales >= 10.0, 'all': np.ones(len(scales), dtype=bool)}
    for gname, mask in groups.items():
        idx = np.flatnonzero(mask)
        t, p = truth[idx], pred[idx]
        non_blur, blur = t != BLUR, t == BLUR
        e = {'n': int(len(idx)), 'n_non_blur': int(non_blur.sum()),
             'n_blur': int(blur.sum()), 'accuracy': float(np.mean(t == p))}
        if non_blur.sum():
            e['fp_blur'] = int(np.sum(p[non_blur] == BLUR))
            e['fp_unsure'] = int(np.sum(p[non_blur] == UNSURE))
            e['fp_blur_rate'] = float(e['fp_blur'] / non_blur.sum())
            e['fp_unsure_rate'] = float(e['fp_unsure'] / non_blur.sum())
        if blur.sum():
            e['recall_blur'] = int(np.sum(p[blur] == BLUR))
            e['missed_as_good'] = int(np.sum(p[blur] == GOOD))
            e['recall_blur_rate'] = float(e['recall_blur'] / blur.sum())
        out[gname] = e
    return out


def run(label, model_path, feat_path, overrides, out, description=''):
    d = np.load(feat_path, allow_pickle=True)
    X, truth, scales, names = d['X'], np.array(d['labels']), d['scales'], d['names']
    clf = STMClassifierCNN()
    if not clf.load_model(model_path):
        print(f'!! {label}: 模型加载失败')
        return None
    saved = {k: getattr(Config, k, None) for k in SWEEP_KEYS}
    for k, v in overrides.items():
        setattr(Config, k, v)
    preds = clf.predict_batch([x for x in X])
    for k, v in saved.items():
        if v is not None:
            setattr(Config, k, v)
    pred = np.array([p for p, _ in preds])
    conf = np.array([c for _, c in preds])

    result = {'label': label, 'description': description, 'overrides': overrides,
              'n_features': int(X.shape[1])}
    result.update(breakdown(truth, pred, scales))
    result['accuracy_all'] = float(np.mean(pred == truth))
    result['macro_f1'] = float(np.mean([
        2 * np.sum((pred == c) & (truth == c)) /
        max(1, np.sum(pred == c) + np.sum(truth == c))
        for c in sorted(set(truth.tolist()) | set(pred.tolist()))]))
    result['small_scale_detail'] = [
        dict(name=str(names[i]), scale=float(scales[i]), truth=str(truth[i]),
             pred=str(pred[i]), conf=float(conf[i]))
        for i in np.flatnonzero(scales < 10.0)]
    e = result['small_lt10']
    print(f"  {label:26s} 小比例图 n={e['n']:2d} acc={e['accuracy']:.1%} "
          f"误判模糊={e['fp_blur']}/{e['n_non_blur']}({e['fp_blur_rate']:.1%}) "
          f"误判不确定={e['fp_unsure']}({e['fp_unsure_rate']:.1%}) "
          f"模糊召回={e['recall_blur']}/{e['n_blur']}({e['recall_blur_rate']:.1%})")
    if out is not None:
        out[label] = result
    return result


def main():
    out = {}
    prepare_v15_model()
    v15 = os.path.join(DUMP, 'v15model', 'stm_classifier')
    v16 = os.path.join(PROJ, 'models', 'saved_models', 'stm_classifier')
    f15 = os.path.join(DUMP, 'features_v15.npz')
    f16 = os.path.join(DUMP, 'features_v16.npz')
    enabled = dict(SMALL_SCALE_BLUR_RELIEF_ENABLED=True,
                   SMALL_SCALE_BLUR_MIN_CONFIDENCE=Config.SMALL_SCALE_BLUR_MIN_CONFIDENCE,
                   SMALL_SCALE_BLUR_CONFIDENCE_GAIN=Config.SMALL_SCALE_BLUR_CONFIDENCE_GAIN,
                   SMALL_SCALE_BLUR_MAX_CONFIDENCE=Config.SMALL_SCALE_BLUR_MAX_CONFIDENCE)
    disabled = dict(enabled, SMALL_SCALE_BLUR_RELIEF_ENABLED=False)

    print('===== A/B/C 对照 =====')
    run('A_v15_baseline', v15, f15, disabled, out, 'v15 模型 + v15 特征（改动前）')
    run('C_v16_relief_off', v16, f16, disabled, out, 'v16 重训模型，关闭预测期放宽')
    run('B_v16_relief_on', v16, f16, enabled, out, 'v16 重训模型 + 预测期放宽（当前默认）')

    print('\n===== S 门槛扫描（v16 模型，仅小比例图 <10nm）=====')
    print(f"{'MIN_CONF':>8} {'GAIN':>5} {'门槛@5nm':>8} {'误判模糊':>8} {'误判不确定':>10} {'模糊召回':>8} {'档内准确率':>10}")
    sweep = {}
    for base in [0.5, 0.6, 0.7]:
        for gain in [0.0, 0.15, 0.25, 0.35, 0.5]:
            ov = dict(enabled, SMALL_SCALE_BLUR_MIN_CONFIDENCE=base,
                      SMALL_SCALE_BLUR_CONFIDENCE_GAIN=gain)
            key = f'S_base{base}_gain{gain}'
            r = run(key, v16, f16, ov, None)
            e = r['small_lt10']
            sweep[key] = {'base': base, 'gain': gain,
                          'threshold_at_5nm': min(base + gain * 0.5805,
                                                  Config.SMALL_SCALE_BLUR_MAX_CONFIDENCE),
                          'fp_blur': e['fp_blur'], 'n_non_blur': e['n_non_blur'],
                          'fp_unsure': e['fp_unsure'], 'recall_blur': e['recall_blur'],
                          'n_blur': e['n_blur'], 'accuracy': e['accuracy']}
            print(f"{base:>8} {gain:>5} {sweep[key]['threshold_at_5nm']:>8.3f} "
                  f"{e['fp_blur']}/{e['n_non_blur']:>2} "
                  f"{e['fp_unsure']}/{e['n_non_blur']:>2} "
                  f"{e['recall_blur']}/{e['n_blur']:>2} {e['accuracy']:>10.1%}")

    out['_sweep'] = sweep
    path = os.path.join(DUMP, 'ab_scale.json')
    json.dump(out, open(path, 'w', encoding='utf-8'), ensure_ascii=False, indent=2)
    print(f'\n已写入 {path}')


if __name__ == '__main__':
    main()
