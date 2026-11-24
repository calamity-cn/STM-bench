# -*- coding: utf-8 -*-
"""AutoLabelWorker 线程链路离屏回归测试（修复 NameError 后的防回归）。

用法:
  QT_QPA_PLATFORM=offscreen "python" ^
      "scripts/test_auto_label_worker.py"

覆盖:
  W1 worker 正常路径：真实 QThread + progress/finished 信号逐张回调
  W2 worker 异常兜底：collect_predictions 抛异常 → train_failed 结果（不崩线程）
  D1 完整弹窗流程：start_auto_labeling → 后台线程 → on_finished → accept，
     进度条与进度文案被逐张回调更新
标签器用 Fake 替身（真实 collect_predictions 已在历史测试验证过，此处只测链路）。
沙盒重定向 Config 数据目录，唯一名不清理。
"""
import os
import sys
import time

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BASE)
os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')

from PyQt5.QtWidgets import QApplication, QMessageBox
from PyQt5.QtCore import QThread

from config import Config

SBX = os.path.join(Config.BASE_DIR, '_sbx_%s' % time.strftime('%H%M%S'))
os.makedirs(SBX, exist_ok=True)
Config.IMAGE_DIR = SBX
Config.JSON_DIR = SBX
Config.ANNOTATION_DIR = SBX
# 防止任何路径意外写模型
Config.MODEL_DIR = SBX
Config.MODEL_PATH = os.path.join(SBX, 'model.pth')

QBOX = {'question': None, 'info': None, 'warn': None}
QMessageBox.question = staticmethod(lambda *a, **k: QBOX['question'])
QMessageBox.information = staticmethod(lambda *a, **k: QBOX['info'])
QMessageBox.warning = staticmethod(lambda *a, **k: QBOX['warn'])

app = QApplication.instance() or QApplication(sys.argv)

import views.widgets.auto_label_dialog as almod
from views.widgets.auto_label_dialog import AutoLabelWorker, AutoLabelDialog

FAKE_RESULTS = [
    {'status': 'success', 'image': 'a.png', 'label': '图像模糊',
     'confidence': 0.91, 'bad_categories': ['图像模糊']},
    {'status': 'success', 'image': 'b.png', 'label': '好图片',
     'confidence': 0.88, 'bad_categories': []},
]


class BoomLabeler(object):
    def collect_predictions(self, th, progress_callback=None):
        raise RuntimeError('boom')


PASS_COUNT = [0]
FAIL_COUNT = [0]


def check(name, cond, detail=''):
    if cond:
        PASS_COUNT[0] += 1
        print('[PASS] %s' % name)
    else:
        FAIL_COUNT[0] += 1
        print('[FAIL] %s  %s' % (name, detail))


# ---------- W2: 异常兜底（直接同步调 run，信号无接收者也安全） ----------
almod.AutoLabeler = BoomLabeler
w = AutoLabelWorker(0.8)
out = {}
w.finished.connect(lambda r: out.update(r=r))
w.run()
r0 = (out.get('r') or [{}])[0]
check('W2a 异常转 train_failed', r0.get('status') == 'train_failed', str(r0))
check('W2b message 含原始错误', 'boom' in str(r0.get('message', '')),
      str(r0.get('message')))


# ---------- W1: 正常路径（真实 QThread 线程模式） ----------
class FakeLabeler(object):
    def collect_predictions(self, th, progress_callback=None):
        progress_callback(1, 2, 'a.png')
        progress_callback(2, 2, 'b.png')
        return list(FAKE_RESULTS)

    def get_summary(self):
        return {'total_images': 10, 'annotated': 60, 'remaining': 2}


almod.AutoLabeler = FakeLabeler

prog = []
got = {}
thread = QThread()
worker = AutoLabelWorker(0.8)
worker.moveToThread(thread)
worker.progress.connect(lambda d, t, n: prog.append((d, t, n)))
worker.finished.connect(lambda res: got.update(res=res))
thread.started.connect(worker.run)
thread.start()
deadline = time.time() + 15
while time.time() < deadline and 'res' not in got:
    app.processEvents()
    time.sleep(0.01)
thread.quit()
thread.wait(5000)
check('W1a finished 收到结果', 'res' in got, str(list(got)))
check('W1b 结果内容正确',
      got.get('res') == FAKE_RESULTS, str(got.get('res')))
check('W1c progress 逐张回调', prog == [(1, 2, 'a.png'), (2, 2, 'b.png')],
      str(prog))
check('W1d 线程正常退出', not thread.isRunning())


# ---------- D1: 完整弹窗流程 ----------
dlg = AutoLabelDialog()
dlg.hide()
QBOX['question'] = QMessageBox.Yes
dlg.start_auto_labeling()
deadline = time.time() + 15
while time.time() < deadline:
    app.processEvents()
    if dlg.results:
        break
    time.sleep(0.01)
check('D1a results 传回弹窗', dlg.results == FAKE_RESULTS, str(dlg.results))
check('D1b 弹窗 accept 关闭', dlg.result() == 1, str(dlg.result()))
check('D1c 进度条被逐张更新', dlg.progress_bar.value() == 2,
      str(dlg.progress_bar.value()))
check('D1d 进度文案含文件名', 'b.png' in dlg.progress_label.text(),
      dlg.progress_label.text())
check('D1e 按钮恢复可用', dlg.start_btn.isEnabled() and
      dlg.cancel_btn.isEnabled())

print('')
print('==== PASS %d / FAIL %d ====' % (PASS_COUNT[0], FAIL_COUNT[0]))
print('sandbox: %s' % SBX)
sys.exit(1 if FAIL_COUNT[0] else 0)
