# -*- coding: utf-8 -*-
"""诊断 cuDNN error: CUDNN_STATUS_EXECUTION_FAILED_CUDART。

逐架构 × 输入尺寸在 CUDA 上跑 前向+反向，定位哪一组配置触发失败；
再分别用"禁用 cuDNN"复测，确认绕行方案是否有效。

用法:
  "python" scripts/diag_cudnn_error.py
"""
import os
import sys
import traceback

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BASE)

import numpy as np
import torch

print('torch:', torch.__version__)
print('cuda available:', torch.cuda.is_available())
print('cuda version:', torch.version.cuda)
print('cudnn version:', torch.backends.cudnn.version())
print('cudnn enabled:', torch.backends.cudnn.enabled)
print('cudnn benchmark:', torch.backends.cudnn.benchmark)
if torch.cuda.is_available():
    print('gpu:', torch.cuda.get_device_name(0))
    free, total = torch.cuda.mem_get_info()
    print(f'gpu mem: free {free/1e9:.1f}GB / total {total/1e9:.1f}GB')
print('-' * 60)

from models.stm_classifier import STMClassifierCNN

ARCHS = ['resnet50', 'efficientnet_b0', 'convnext_tiny', 'swin_t',
         'light', 'standard']
INPUT_SIZES = [32, 64]
N, DIM = 24, 307   # batch=24，两个尺寸都测

rng = np.random.default_rng(0)
feats = rng.normal(size=(N, DIM)).astype('float32').tolist()
labels = ['好图片'] * 12 + ['图像模糊'] * 12


def run_one(architecture, input_size, disable_cudnn):
    """在独立进程里跑会更干净，但先用同进程顺序跑收集信息。"""
    torch.backends.cudnn.enabled = not disable_cudnn
    try:
        clf = STMClassifierCNN(
            input_size=input_size, batch_size=8, epochs=1,
            architecture=architecture,
        )
        ok, msg = clf.train(feats, labels, verbose=0)
        if not ok:
            return f'TRAIN_REFUSED: {msg[:80]}'
        return 'OK'
    except RuntimeError as error:
        return f'RuntimeError: {str(error)[:120]}'
    except Exception as error:  # noqa: BLE001
        return f'{type(error).__name__}: {str(error)[:120]}'


results = {}
for architecture in ARCHS:
    for input_size in INPUT_SIZES:
        for disable_cudnn in (False, True):
            tag = f'{architecture} input={input_size} cudnn={"off" if disable_cudnn else "on"}'
            try:
                result = run_one(architecture, input_size, disable_cudnn)
            except Exception:
                result = 'HARD_CRASH: ' + traceback.format_exc()[-200:]
            results[tag] = result
            print(f'[{result[:12]:<12}] {tag}  ->  {result[:160]}')
            # 每次跑完清一把显存，避免上一轮 OOM 干扰下一轮
            torch.cuda.empty_cache() if torch.cuda.is_available() else None

print('-' * 60)
print('结论候选：')
for tag, result in results.items():
    if result != 'OK':
        print(f'  失败: {tag}  ->  {result[:160]}')
