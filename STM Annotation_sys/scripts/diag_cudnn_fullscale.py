# -*- coding: utf-8 -*-
"""按真实训练规模复现 cuDNN 报错：~5000 样本、batch 32、ResNet-50、64x64。

用法:
  "python" scripts/diag_cudnn_fullscale.py
"""
import os
import sys
import time
import traceback

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BASE)

import numpy as np
import torch

from models.stm_classifier import STMClassifierCNN

N = int(sys.argv[1]) if len(sys.argv) > 1 else 5000
ARCH = sys.argv[2] if len(sys.argv) > 2 else 'resnet50'

rng = np.random.default_rng(42)
# 模拟真实场景：8 类不均衡，特征带轻微信号
feats = rng.normal(size=(N, 307)).astype('float32')
labels = []
classes = ['好图片', '图像模糊', '噪音过大', '漂移', '针尖问题', '其他问题']
cuts = [0.1, 0.45, 0.75, 0.85, 0.93, 1.0]
start = 0
for idx, cut in enumerate(cuts):
    end = int(N * cut)
    block = feats[start:end]
    block[:, idx % 307] += 1.0
    labels.extend([classes[idx]] * (end - start))
    start = end
feats = feats.tolist()

print(f'规模: {N} 样本, 架构 {ARCH}, torch {torch.__version__}')
free, total = torch.cuda.mem_get_info()
print(f'训练前显存: free {free/1e9:.2f}GB / {total/1e9:.2f}GB')

clf = STMClassifierCNN(
    input_size=128, batch_size=32, epochs=1,
    architecture=ARCH,
)
t0 = time.time()
try:
    ok, msg = clf.train(feats, labels, verbose=1)
    print(f'result ok={ok}  耗时 {time.time()-t0:.0f}s')
    print(msg[:400])
except RuntimeError as error:
    print(f'RuntimeError: {error}')
    traceback.print_exc()
free, _ = torch.cuda.mem_get_info()
print(f'训练后显存: free {free/1e9:.2f}GB')
