# -*- coding: utf-8 -*-
"""导出固定公开划分（5 种子 × 3 路）：train / val / test 文件名列表。

与 run_paper_eval.py 完全同协议：先分层隔离 15% test，其余 85% 内 80:20 切 train/val。
标签口径：好图片=good；具体缺陷名=bad；无用/不确定/未分类排除。
输出：data/reports/benchmark/splits/<seed>/{train,val,test}.txt（每行一个图片全名）
      + data/reports/benchmark/splits/split_manifest.json（种子、比例、样本数）
"""
import os, json, sys
import numpy as np
from sklearn.model_selection import train_test_split

BASE=os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0,BASE)

CACHE=os.path.join(BASE,'data','cache','training_features.npz')
ANNOT=os.path.join(BASE,'data','annotations')
OUT=os.path.join(BASE,'data','reports','benchmark','splits')
SEEDS=[101,202,303,404,505]
TEST_FRAC=0.15; VAL_FRAC=0.2

d=np.load(CACHE,allow_pickle=True)
names=[str(n) for n in d['names']]
labels=[]
for n in names:
    jp=os.path.join(ANNOT,n+'.json')
    if not os.path.exists(jp): labels.append(None); continue
    import json as _j
    a=_j.load(open(jp,encoding='utf-8-sig'))
    lab=(a.get('label') or '').strip()
    labels.append('good' if lab=='好图片' else (None if lab in ('无用图像','不确定','未分类') else 'bad'))
keep=[i for i,l in enumerate(labels) if l]
names=[names[i] for i in keep]; labels=[labels[i] for i in keep]
print('n=',len(names),'good=',labels.count('good'))

manifest=dict(protocol='stratified 15% test, then 80:20 train/val on remaining 85%',
              seeds=SEEDS,test_frac=TEST_FRAC,val_frac_of_dev=VAL_FRAC,
              n_samples=len(names),n_good=labels.count('good'),
              label_rule='好图片=good; specific defect labels=bad; 无用/不确定/未分类 excluded')
for seed in SEEDS:
    idx=np.arange(len(names))
    dev,test=train_test_split(idx,test_size=TEST_FRAC,random_state=seed,stratify=labels)
    tr,val=train_test_split(dev,test_size=VAL_FRAC,random_state=seed,stratify=[labels[i] for i in dev])
    sd=os.path.join(OUT,str(seed)); os.makedirs(sd,exist_ok=True)
    for split,ids in [('train',tr),('val',val),('test',test)]:
        with open(os.path.join(sd,split+'.txt'),'w',encoding='utf-8') as f:
            f.write('\n'.join(names[i] for i in ids)+'\n')
    manifest[str(seed)]={s:len(ids) for s,ids in [('train',tr),('val',val),('test',test)]}
os.makedirs(OUT,exist_ok=True)
with open(os.path.join(OUT,'split_manifest.json'),'w',encoding='utf-8') as f:
    json.dump(manifest,f,ensure_ascii=False,indent=2)
print('saved ->',OUT)
