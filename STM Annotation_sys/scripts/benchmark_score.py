# -*- coding: utf-8 -*-
"""benchmark 评分脚本：读预测概率 CSV，在 val 上按代价约束标定阈值，
在 held-out test 上输出 Table 2 的五项指标（mean±sd 跨种子）。

用法:
  python scripts/benchmark_score.py --predictions <pred.csv> [--splits <dir>] [--json <out.json>]

pred.csv 列: seed, image, p_good  （p_good = 判为好图的概率，0~1）
splits 目录默认 data/reports/benchmark/splits
阈值: 在 val 上扫描 0.05~0.95 步长 0.005，最小化
      cost = good_miss_cost * 漏好图 + bad_as_good_cost * 坏图判好，
      并约束 good recall >= min_good_recall（默认 12/5/0.74）。
"""
import os, argparse, csv, json, collections
import numpy as np
from sklearn.metrics import accuracy_score, balanced_accuracy_score, roc_auc_score

BASE=os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

def read_splits(d, seed):
    out={}
    for k in ('train','val','test'):
        with open(os.path.join(d,str(seed),k+'.txt'),encoding='utf-8') as f:
            out[k]=[line.strip() for line in f if line.strip()]
    return out

def read_preds(path):
    rows=collections.defaultdict(dict)
    with open(path,encoding='utf-8-sig',newline='') as f:
        for r in csv.DictReader(f):
            rows[int(r['seed'])][r['image']]=float(r['p_good'])
    return rows

def score(seed, paths, preds, good_cost=12.0, bad_cost=5.0, floor=0.74):
    # 标签由文件名对应的标注读取
    import json as _j
    def label_of(n):
        jp=os.path.join(BASE,'data','annotations',n+'.json')
        a=_j.load(open(jp,encoding='utf-8-sig'))
        return 1 if (a.get('label') or '').strip()=='好图片' else 0
    yval=np.array([label_of(n) for n in paths['val']])
    ytest=np.array([label_of(n) for n in paths['test']])
    pv=np.array([preds[seed][n] for n in paths['val']])
    pt=np.array([preds[seed][n] for n in paths['test']])
    best=None
    for th in np.arange(0.05,0.951,0.005):
        pred=pv>=th
        rec=float(np.sum(pred&(yval==1)))/max(1,int((yval==1).sum()))
        if rec<floor: continue
        cost=good_cost*int(np.sum((~pred)&(yval==1)))+bad_cost*int(np.sum(pred&(yval==0)))
        if best is None or cost<best[0]: best=(cost,float(th))
    th=best[1] if best else 0.5
    pred=pt>=th
    return dict(seed=seed,threshold=round(th,3),
        n_test=int(len(ytest)),
        accuracy=float(accuracy_score(ytest,pred)),
        balanced_accuracy=float(balanced_accuracy_score(ytest,pred)),
        auc=float(roc_auc_score(ytest,pt)),
        good_recall=float(np.sum(pred&(ytest==1))/max(1,int((ytest==1).sum()))),
        bad_as_good=int(np.sum(pred&(ytest==0))))

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--predictions',required=True)
    ap.add_argument('--splits',default=os.path.join(BASE,'data','reports','benchmark','splits'))
    ap.add_argument('--good-cost',type=float,default=12.0)
    ap.add_argument('--bad-cost',type=float,default=5.0)
    ap.add_argument('--floor',type=float,default=0.74)
    ap.add_argument('--json',default='')
    a=ap.parse_args()
    preds=read_preds(a.predictions)
    rows=[]
    for seed in sorted(preds):
        paths=read_splits(a.splits,seed)
        rows.append(score(seed,paths,preds,a.good_cost,a.bad_cost,a.floor))
    print(f"{'seed':>5} {'th':>6} {'acc':>8} {'bal':>8} {'auc':>8} {'recall':>8} {'B->G':>6}")
    for r in rows:
        print(f"{r['seed']:>5} {r['threshold']:>6.3f} {r['accuracy']:>8.4f} "
              f"{r['balanced_accuracy']:>8.4f} {r['auc']:>8.4f} "
              f"{r['good_recall']:>8.4f} {r['bad_as_good']:>6}")
    keys=('accuracy','balanced_accuracy','auc','good_recall')
    print('\nmean +/- sd:')
    for k in keys:
        v=[r[k] for r in rows]
        print(f'  {k:<20} {np.mean(v):.4f} +/- {np.std(v):.4f}')
    if a.json:
        with open(a.json,'w',encoding='utf-8') as f:
            json.dump(dict(rows=rows,mean={k:float(np.mean([r[k] for r in rows])) for k in keys},
                           sd={k:float(np.std([r[k] for r in rows])) for k in keys}),f,indent=2)
        print('saved ->',a.json)

if __name__=='__main__': main()
