# -*- coding: utf-8 -*-
"""GPU 后端错误容错（train_with_gpu_fallback）回归测试。

用法:
  QT_QPA_PLATFORM=offscreen "python" ^
      scripts/test_cudnn_fallback.py

覆盖:
  F1  _is_gpu_backend_error 分类（cuDNN/CUDART/OOM → True；assert/普通 → False）
  F2  正常路径：无错误时直接训练成功，不产生 fallback note
  F3  第一次 cuDNN 错误 → 自动禁用 cuDNN 重试成功，消息含降级说明
  F4  显存不足错误 → batch 减半重试成功
  F5  重试仍失败 → 返回 (False, 友好中文提示)，不抛异常
  F6  device-side assert（代码 bug）→ 原样抛出，不降级
  F7  TrainingManager.train 走容错入口（monkeypatch 下仍成功）
  CL0 swin_t 预设已换成实测不塌缩的 adamw 1e-4 / wd 5e-3
  CL1 _is_degenerate_model：混淆矩阵列退化（全判一类）识别
  CL2 塌缩守卫：重训成功且更优 → 采用重训结果
  CL3 塌缩守卫：重训失败 → 恢复首次模型，学习率还原
  CL4 塌缩守卫：重训仍退化/没更好 → 恢复首次模型
"""
import os
import sys

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BASE)
os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')

import numpy as np

PASS = []
FAIL = []


def check(name, condition, detail=''):
    if condition:
        PASS.append(name)
        print(f'  PASS  {name}')
    else:
        FAIL.append(f'{name} {detail}')
        print(f'  FAIL  {name}  {detail}')


import tempfile

SBX = tempfile.mkdtemp(prefix='_cudnn_')

from config import Config

Config.REPORT_DIR = os.path.join(SBX, 'reports')
Config.MODEL_DIR = SBX
Config.MODEL_PATH = os.path.join(SBX, 'stm_classifier')

import torch

from models.stm_classifier import STMClassifierCNN
from core.training_manager import TrainingManager

CUDNN_ERR = 'RuntimeError: cuDNN error: CUDNN_STATUS_EXECUTION_FAILED_CUDART'
OOM_ERR = 'CUDA out of memory. Tried to allocate 2.50 GiB'


def make_synthetic(n_per_class=30, dim=307):
    rng = np.random.default_rng(0)
    feats = rng.normal(size=(n_per_class * 2, dim)).astype('float32')
    feats[:n_per_class, 0] += 1.0
    labels = ['好图片'] * n_per_class + ['图像模糊'] * n_per_class
    return feats.tolist(), labels


feats, labels = make_synthetic()

# ======================================================================
print('\n[F1] GPU 错误分类')
clf0 = STMClassifierCNN(architecture='light', epochs=1)
check('F1a cuDNN 错误识别', clf0._is_gpu_backend_error(CUDNN_ERR))
check('F1b CUDART 错误识别',
      clf0._is_gpu_backend_error('RuntimeError: CUDART error: 999'))
check('F1c OOM 识别', clf0._is_gpu_backend_error(OOM_ERR))
check('F1d device-side assert 不降级（代码 bug）',
      not clf0._is_gpu_backend_error(
          'CUDA error: device-side assert triggered'))
check('F1e 普通 RuntimeError 不降级',
      not clf0._is_gpu_backend_error('expected dim 0 to be 3'))

# ======================================================================
print('\n[F2] 正常路径')
clf = STMClassifierCNN(architecture='light', epochs=3)
ok, msg = clf.train_with_gpu_fallback(feats, labels, verbose=0)
check('F2a 正常训练成功', ok, msg[:120])
check('F2b 无降级说明', clf.training_fallback_note is None)
check('F2c cuDNN 保持开启', torch.backends.cudnn.enabled is True)

# ======================================================================
print('\n[F3] cuDNN 错误 → 禁用 cuDNN 重试')
orig_train = STMClassifierCNN.train
calls = {'n': 0}
# 临时关闭塌缩守卫：本段只测 GPU 容错（守卫会在小样本少 epoch 的
# 合成数据上识别出退化并追加一次重训，干扰调用次数断言，CL 段单独测它）
Config.COLLAPSE_RETRY_ENABLED = False


def flaky_train(self, features_list, labels_list, verbose=1):
    calls['n'] += 1
    if calls['n'] == 1:
        raise RuntimeError(CUDNN_ERR)
    return orig_train(self, features_list, labels_list, verbose=verbose)


STMClassifierCNN.train = flaky_train
try:
    clf3 = STMClassifierCNN(architecture='light', epochs=3)
    ok3, msg3 = clf3.train_with_gpu_fallback(feats, labels, verbose=0)
    check('F3a 降级重试成功', ok3, msg3[:120])
    check('F3b 共调用两次（首次失败 + 重试）', calls['n'] == 2, str(calls))
    check('F3c cuDNN 已被禁用', torch.backends.cudnn.enabled is False)
    check('F3d 消息含降级说明', '⚙️' in msg3 and 'cuDNN' in msg3, msg3[-120:])
    check('F3e fallback note 已记录', clf3.training_fallback_note is not None)
finally:
    STMClassifierCNN.train = orig_train
    torch.backends.cudnn.enabled = True
    Config.COLLAPSE_RETRY_ENABLED = True

# ======================================================================
print('\n[F4] 显存不足 → batch 减半重试')
calls['n'] = 0


def oom_train(self, features_list, labels_list, verbose=1):
    calls['n'] += 1
    if calls['n'] == 1:
        raise RuntimeError(OOM_ERR)
    return orig_train(self, features_list, labels_list, verbose=verbose)


STMClassifierCNN.train = oom_train
try:
    clf4 = STMClassifierCNN(architecture='light', epochs=3, batch_size=32)
    ok4, msg4 = clf4.train_with_gpu_fallback(feats, labels, verbose=0)
    check('F4a 降级重试成功', ok4, msg4[:120])
    check('F4b batch 减半', clf4.batch_size == 16, str(clf4.batch_size))
    check('F4c cuDNN 未被动', torch.backends.cudnn.enabled is True)
    check('F4d 消息含 batch 调整说明', 'batch size' in msg4, msg4[-120:])
finally:
    STMClassifierCNN.train = orig_train

# ======================================================================
print('\n[F5] 重试仍失败 → 友好提示')
calls['n'] = 0


def always_fail_train(self, features_list, labels_list, verbose=1):
    calls['n'] += 1
    raise RuntimeError(CUDNN_ERR)


STMClassifierCNN.train = always_fail_train
try:
    clf5 = STMClassifierCNN(architecture='light', epochs=3)
    ok5, msg5 = clf5.train_with_gpu_fallback(feats, labels, verbose=0)
    check('F5a 返回失败而不抛异常', ok5 is False)
    check('F5b 共调用两次（只重试一次）', calls['n'] == 2, str(calls))
    check('F5c 中文建议齐全',
          all(t in msg5 for t in ('显存', '重新打开', '驱动')))
    check('F5d 含原始错误摘录', 'CUDNN_STATUS' in msg5)
finally:
    STMClassifierCNN.train = orig_train
    torch.backends.cudnn.enabled = True

# ======================================================================
print('\n[F6] device-side assert 原样抛出')


def assert_train(self, features_list, labels_list, verbose=1):
    raise RuntimeError('CUDA error: device-side assert triggered')


STMClassifierCNN.train = assert_train
try:
    clf6 = STMClassifierCNN(architecture='light', epochs=3)
    raised = False
    try:
        clf6.train_with_gpu_fallback(feats, labels, verbose=0)
    except RuntimeError as error:
        raised = 'assert' in str(error)
    check('F6a assert 错误原样抛出（不降级不吞掉）', raised is True)
finally:
    STMClassifierCNN.train = orig_train

# ======================================================================
print('\n[F7] TrainingManager 走容错入口')
calls['n'] = 0
Config.COLLAPSE_RETRY_ENABLED = False


def flaky2_train(self, features_list, labels_list, verbose=1):
    calls['n'] += 1
    if calls['n'] == 1:
        raise RuntimeError(CUDNN_ERR)
    return orig_train(self, features_list, labels_list, verbose=verbose)


STMClassifierCNN.train = flaky2_train
try:
    tm = TrainingManager()
    ok7, msg7 = tm.train(feats, labels, verbose=0, architecture='light')
    check('F7a TrainingManager 经降级后训练成功', ok7, msg7[:120])
    check('F7b 容错入口被调用（两次）', calls['n'] == 2, str(calls))
    check('F7c 报告路径仍正常生成', bool(tm.training_stats.get('report_path')))
finally:
    STMClassifierCNN.train = orig_train
    torch.backends.cudnn.enabled = True
    Config.COLLAPSE_RETRY_ENABLED = True

# ======================================================================
print('\n[CL0] swin_t 预设（实测 A/B/C 对比后修正）')
check('CL0a swin_t 预设 = adamw 1e-4 / wd 5e-3',
      Config.ARCHITECTURE_PRESETS['swin_t'] == {
          'optimizer': 'adamw', 'lr': 1e-4, 'weight_decay': 5e-3},
      str(Config.ARCHITECTURE_PRESETS['swin_t']))
check('CL0b 塌缩守卫默认开启',
      bool(getattr(Config, 'COLLAPSE_RETRY_ENABLED', False)))
check('CL0c 重训学习率因子 = 0.2',
      float(getattr(Config, 'COLLAPSE_RETRY_LR_FACTOR', 0)) == 0.2)

# ======================================================================
print('\n[CL1] _is_degenerate_model 识别')
clf1 = STMClassifierCNN(architecture='light', epochs=1)


def set_eval(clf, cm, labels=('好图片', '图像模糊')):
    clf.last_eval = {'confusion_matrix': cm, 'cm_labels': list(labels)}


set_eval(clf1, [[0, 10], [0, 30]])   # 预测列 0 全零 → 全判第二类
check('CL1a 全判一类 → 退化', clf1._is_degenerate_model())
set_eval(clf1, [[8, 2], [3, 27]])    # 两列都非零 → 正常
check('CL1b 两类都有预测 → 不退化', not clf1._is_degenerate_model())
set_eval(clf1, [[0, 10]])            # 单类别 → 无从谈起
check('CL1c 单类别不判退化', not clf1._is_degenerate_model())
set_eval(clf1, [[0, 0], [0, 40]], labels=('好图片', '图像模糊'))
check('CL1d 真实类别缺席验证集 → 不判退化', not clf1._is_degenerate_model())
clf1.last_eval = {}
check('CL1e 空 eval 不判退化', not clf1._is_degenerate_model())
clf1.last_eval = {'confusion_matrix': [], 'cm_labels': ['a', 'b']}
check('CL1f 空混淆矩阵不判退化', not clf1._is_degenerate_model())

# ======================================================================
# 后续场景共用：先真实训练一次拿到合法状态，再把 last_eval 伪造成退化
print('\n[CL2] 塌缩守卫：重训成功且更优')
base_clf = STMClassifierCNN(architecture='light', epochs=2)
ok_base, msg_base = base_clf.train(feats, labels, verbose=0)
check('CL2a 基线训练成功', ok_base, msg_base[:120])
base_lr = float(base_clf.learning_rate)
# 伪造退化状态作为"首次训练"快照
set_eval(base_clf, [[0, 10], [0, 30]])
base_clf.last_eval['best_balanced_acc'] = 0.5
snap_eval = dict(base_clf.last_eval)

calls['n'] = 0
LR_SEEN = {}


def good_retry(self, features_list, labels_list, verbose=1):
    calls['n'] += 1
    LR_SEEN['retry_lr'] = float(self.learning_rate)
    ok, msg = orig_train(self, features_list, labels_list, verbose=verbose)
    set_eval(self, [[8, 2], [3, 27]])
    self.last_eval['best_balanced_acc'] = 0.85
    return True, msg + 'RETRY-OK'


STMClassifierCNN.train = good_retry
try:
    ok2, msg2 = base_clf._collapse_retry_once(feats, labels, 0)
    check('CL2b 重训被采用', ok2 is True, str(ok2))
    check('CL2c 消息含降学习率说明', '⚙️' in msg2 and '退化' in msg2, msg2[-120:])
    check('CL2d 重训用了降后的学习率',
          abs(LR_SEEN.get('retry_lr', -1) - base_lr * 0.2) < 1e-12,
          f'{LR_SEEN} vs {base_lr}')
    check('CL2e 学习率已还原', float(base_clf.learning_rate) == base_lr)
    check('CL2f 重训后不退化', not base_clf._is_degenerate_model())
    check('CL2g 重训标记已复位',
          not getattr(base_clf, '_collapse_retry_active', True))
finally:
    STMClassifierCNN.train = orig_train

# ======================================================================
print('\n[CL3] 塌缩守卫：重训失败 → 恢复首次模型')
base_clf2 = STMClassifierCNN(architecture='light', epochs=2)
base_clf2.train(feats, labels, verbose=0)
set_eval(base_clf2, [[0, 10], [0, 30]])
base_clf2.last_eval['best_balanced_acc'] = 0.5
snap2 = dict(base_clf2.last_eval)
base_lr2 = float(base_clf2.learning_rate)
calls['n'] = 0
LR_SEEN2 = {}


def fail_retry(self, features_list, labels_list, verbose=1):
    calls['n'] += 1
    LR_SEEN2['retry_lr'] = float(self.learning_rate)
    set_eval(self, [[5, 5], [5, 25]])  # 重训把状态改乱了
    self.last_eval['best_balanced_acc'] = 0.9
    return False, 'boom'


STMClassifierCNN.train = fail_retry
try:
    ok3, info3 = base_clf2._collapse_retry_once(feats, labels, 0)
    check('CL3a 返回未采用', ok3 is False, str(ok3))
    check('CL3b last_eval 已恢复为首次快照',
          base_clf2.last_eval.get('confusion_matrix') == snap2.get(
              'confusion_matrix'))
    check('CL3c 重训用了降后学习率',
          abs(LR_SEEN2.get('retry_lr', -1) - base_lr2 * 0.2) < 1e-12,
          f'{LR_SEEN2} vs {base_lr2}')
    check('CL3d 学习率已还原', float(base_clf2.learning_rate) == base_lr2)
    check('CL3e 重训标记已复位',
          not getattr(base_clf2, '_collapse_retry_active', True))
finally:
    STMClassifierCNN.train = orig_train

# ======================================================================
print('\n[CL4] 塌缩守卫：重训仍退化 → 保留首次模型')
base_clf3 = STMClassifierCNN(architecture='light', epochs=2)
base_clf3.train(feats, labels, verbose=0)
set_eval(base_clf3, [[0, 10], [0, 30]])
base_clf3.last_eval['best_balanced_acc'] = 0.5
snap3 = dict(base_clf3.last_eval)


def degenerate_retry(self, features_list, labels_list, verbose=1):
    set_eval(self, [[0, 40], [0, 0]], labels=('好图片', '图像模糊'))
    self.last_eval['best_balanced_acc'] = 0.5
    return True, 'still degenerate'


STMClassifierCNN.train = degenerate_retry
try:
    ok4, info4 = base_clf3._collapse_retry_once(feats, labels, 0)
    check('CL4a 返回未采用', ok4 is False, str(ok4))
    check('CL4b info 说明未改善', '未优于' in info4, info4)
    check('CL4c last_eval 已恢复为首次快照',
          base_clf3.last_eval.get('confusion_matrix') == snap3.get(
              'confusion_matrix'))
finally:
    STMClassifierCNN.train = orig_train

# ======================================================================
print('\n' + '=' * 60)
print(f'PASS {len(PASS)} / {len(PASS) + len(FAIL)}')
if FAIL:
    print('FAILED:')
    for item in FAIL:
        print('  -', item)
    sys.exit(1)
print('ALL GREEN')
