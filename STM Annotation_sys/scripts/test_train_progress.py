# scripts/test_train_progress.py
"""训练进度/取消机制的回归测试。

背景：训练此前直接跑在 UI 主线程上，几千张图提特征 + 几十个 epoch 会把
界面卡成"假死"。现在分三层支持进度与取消：
  1) AnnotationManager.get_training_data(progress_callback)   —— 提特征进度
  2) STMClassifierCNN(progress_callback / cancel_check)       —— 逐 epoch 进度 + 取消
  3) 主窗口 TrainingWorker(QThread) + QProgressDialog         —— 后台线程 + 进度条

覆盖：
  A. 分类器逐 epoch 进度回调
  B. 分类器取消：cancel_check 置位后当轮 epoch 结束即停，保留最优模型
  C. TrainingManager 把两个回调透传给分类器
  D. 主窗口全链路：train_model() 在后台线程跑完，按钮恢复、无残留线程
     （用假数据 + 假 train，绝不覆盖真实模型文件）

运行：QT_QPA_PLATFORM=offscreen python scripts/test_train_progress.py
"""
import os
import sys
import time

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

import numpy as np

PASS = [0]
FAIL = [0]
FAILED = []


def check(name, cond, detail=''):
    if cond:
        PASS[0] += 1
        print('[PASS] %s' % name)
    else:
        FAIL[0] += 1
        FAILED.append(name)
        print('[FAIL] %s  %s' % (name, detail))


def make_synthetic(n_per_class=20, dim=307):
    """两分类合成数据：第一维带可分信号。"""
    rng = np.random.default_rng(0)
    feats = rng.normal(size=(n_per_class * 2, dim)).astype('float32')
    feats[:n_per_class, 0] += 1.0
    labels = ['好图片'] * n_per_class + ['图像模糊'] * n_per_class
    return feats, labels


def test_classifier_progress_and_cancel():
    from models.stm_classifier import STMClassifierCNN

    feats, labels = make_synthetic()

    # ---------- A. 进度回调 ----------
    # 塌缩守卫会在退化时自动重训一轮（回调序列翻倍），本段只测回调本身，
    # 临时关闭守卫，测完恢复
    from config import Config as _Cfg
    _collapse_saved = _Cfg.COLLAPSE_RETRY_ENABLED
    _Cfg.COLLAPSE_RETRY_ENABLED = False
    seen = []
    clf = STMClassifierCNN(input_size=32, batch_size=8, epochs=3,
                           architecture='light',
                           progress_callback=lambda e, t, ta, va:
                               seen.append((e, t)))
    ok, _ = clf.train(feats, labels, verbose=0)
    _Cfg.COLLAPSE_RETRY_ENABLED = _collapse_saved
    check('A1 训练成功', ok)
    check('A2 每个 epoch 回调一次且序号连续', seen == [(1, 3), (2, 3), (3, 3)],
          str(seen))

    # ---------- B. 取消：第 3 个 epoch 前置位 → 只跑 2 个 ----------
    epochs_seen = []

    def cancel_after_two():
        return len(epochs_seen) >= 2

    clf2 = STMClassifierCNN(input_size=32, batch_size=8, epochs=50,
                            architecture='light',
                            progress_callback=lambda e, t, ta, va:
                                epochs_seen.append(e),
                            cancel_check=cancel_after_two)
    ok2, msg2 = clf2.train(feats, labels, verbose=0)
    check('B1 取消后正常返回且标记 training_cancelled',
          ok2 and clf2.training_cancelled, 'ok=%s cancelled=%s' % (ok2, clf2.training_cancelled))
    check('B2 只跑了 2 个 epoch（当前 epoch 结束即停）',
          epochs_seen == [1, 2], str(epochs_seen))
    check('B3 结果消息注明已中止', '中止' in msg2 or '取消' in msg2, msg2[:60])
    check('B4 训练后模型可预测', clf2.predict(feats[0])[0] in ('好图片', '图像模糊'))

    # ---------- B5. 一个 epoch 都没跑完就取消 → 返回失败 ----------
    clf3 = STMClassifierCNN(input_size=32, batch_size=8, epochs=50,
                            architecture='light', cancel_check=lambda: True)
    ok3, msg3 = clf3.train(feats, labels, verbose=0)
    check('B5 未完成任何 epoch 时取消 → 失败且不保存',
          not ok3 and '取消' in msg3, 'ok=%s' % ok3)


def test_manager_passthrough():
    """C. TrainingManager 把 progress/cancel 回调透传给分类器。

    注意必须重定向 MODEL_PATH，否则训练成功后会覆盖真实模型文件。
    """
    import tempfile
    from config import Config
    from core.training_manager import TrainingManager
    from models.stm_classifier import STMClassifierCNN

    old_dir, old_path = Config.MODEL_DIR, Config.MODEL_PATH
    old_report_dir = Config.REPORT_DIR
    Config.MODEL_DIR = tempfile.mkdtemp(prefix='_train_progress_')
    Config.MODEL_PATH = os.path.join(Config.MODEL_DIR, 'dummy')
    # 训练成功会自动生成报告：必须重定向，否则合成数据报告会覆盖
    # data/reports 下的 latest（曾把用户的真实训练结果顶掉）
    Config.REPORT_DIR = os.path.join(Config.MODEL_DIR, 'reports')
    try:
        # 60 样本：必须 ≥ Config.MIN_TRAINING_SAMPLES(50) 才不会被门槛拦下
        # （转成 list —— 训练管线的输入约定是 list of feature list）
        feats, labels = make_synthetic(30)
        feats = feats.tolist()
        tm = TrainingManager()
        dummy = STMClassifierCNN(input_size=32, batch_size=8, epochs=1,
                                 architecture='light')
        sentinel = {'progress': None, 'cancel': None}
        # train() 以 binary=/binary_backend= 关键字调用 select_classifier，
        # stub 必须接受这些参数
        tm.select_classifier = lambda n, architecture=None, binary=False, \
                binary_backend=None: dummy

        def fake_progress(*_args):
            pass

        def fake_cancel():
            return False

        ok, _ = tm.train(feats, labels, verbose=0, architecture='light',
                         progress_callback=fake_progress,
                         cancel_check=fake_cancel)
        check('C1 训练成功', ok)
        check('C2 progress_callback 已透传',
              dummy.progress_callback is fake_progress)
        check('C3 cancel_check 已透传', dummy.cancel_check is fake_cancel)
        check('C4 训练统计记录了架构',
              tm.training_stats.get('architecture') == 'light',
              str(tm.training_stats))
        sentinel.update(progress=dummy.progress_callback,
                        cancel=dummy.cancel_check)
    finally:
        Config.MODEL_DIR, Config.MODEL_PATH = old_dir, old_path
        Config.REPORT_DIR = old_report_dir


def test_main_window_worker():
    """D. 主窗口全链路：train_model 在后台线程跑，结束后状态恢复。"""
    from PyQt5.QtWidgets import QApplication, QDialog
    from views.main_window import MainWindow

    app = QApplication.instance() or QApplication(sys.argv)
    win = MainWindow()
    win.hide()
    app.processEvents()

    calls = {}

    def fake_get_training_data(progress_callback=None, binary=False):
        if progress_callback is not None:
            progress_callback(30, 30)
        calls['features'] = 30
        return [[0.1] * 307] * 40, ['好图片'] * 20 + ['图像模糊'] * 20

    def fake_train(features, labels, verbose=True, architecture=None,
                   progress_callback=None, cancel_check=None, binary=False, binary_backend=None):
        calls['architecture'] = architecture
        if progress_callback is not None:
            progress_callback(1, 50, 0.4, 0.5)
            progress_callback(2, 50, 0.6, 0.7)
        return True, '训练完成(测试)'

    original_get = win.annotation_manager.get_training_data
    original_train = win.training_manager.train
    win.annotation_manager.get_training_data = fake_get_training_data
    win.training_manager.train = fake_train

    # QMessageBox 的模态弹窗在 offscreen + 隐藏主窗口下会段错误（平台固有问题，
    # 最小复现即可触发），与训练逻辑无关 —— 测试里打桩记录调用。
    from views import main_window as mw_module
    boxes = []
    original_information = mw_module.QMessageBox.information
    mw_module.QMessageBox.information = (
        lambda parent, title, text, *a, **k: boxes.append((title, text))
    )
    try:
        # 固定架构，避免 QSettings 里残留的历史选择影响断言
        idx = win.arch_combo.findData('resnet50')
        win.arch_combo.setCurrentIndex(idx if idx >= 0 else 0)
        win.train_model()
        check('D1 训练线程已启动', win._train_thread is not None
              and win._train_thread.isRunning())
        check('D2 训练期间训练按钮禁用', not win.train_btn.isEnabled())

        deadline = time.time() + 15
        while time.time() < deadline and win._training_running():
            app.processEvents()
            time.sleep(0.02)
        app.processEvents()

        check('D3 后台线程已结束', not win._training_running())
        check('D4 架构选择已传给训练管理器',
              calls.get('architecture') in (None, 'resnet50'),
              str(calls))
        check('D5 训练按钮恢复可用', win.train_btn.isEnabled())
        check('D6 架构下拉框恢复可用', win.arch_combo.isEnabled())
        check('D7 预测按钮已启用', win.predict_btn.isEnabled())
        check('D8 进度框已关闭',
              (lambda d: d is None or not d.isVisible())(
                  win.findChild(QDialog, 'trainingProgressDialog')))
        check('D9 结果消息框弹过一次且带成功标题',
              len(boxes) == 1 and '成功' in boxes[0][0], str(boxes))

        # ---------- D10~D11 连续第二次训练 ----------
        # 回归：线程结束后 deleteLater() 销毁了 C++ 对象，Python 侧还留着引用，
        # 第二次点训练时 isRunning() 抛 RuntimeError，异常冒到 Qt 槽里直接崩溃。
        for _ in range(5):
            app.processEvents()
        win.train_model()
        deadline = time.time() + 15
        while time.time() < deadline and win._training_running():
            app.processEvents()
            time.sleep(0.02)
        for _ in range(5):
            app.processEvents()

        check('D10 连续第二次训练能正常跑完（不再抛 RuntimeError）',
              len(boxes) == 2, '消息框次数=%d' % len(boxes))
        check('D11 训练结束后线程引用已清空',
              win._train_thread is None and win._train_worker is None,
              'thread=%r' % (win._train_thread,))
        check('D12 连续训练后按钮仍可用', win.train_btn.isEnabled())
    finally:
        win.annotation_manager.get_training_data = original_get
        win.training_manager.train = original_train
        mw_module.QMessageBox.information = original_information
        win.hide()


def main():
    print('==== 训练进度/取消机制回归测试 ====')
    test_classifier_progress_and_cancel()
    test_manager_passthrough()
    test_main_window_worker()
    print('')
    print('==== PASS %d / FAIL %d ====' % (PASS[0], FAIL[0]))
    if FAILED:
        print('FAILED: %s' % ', '.join(FAILED))
    return 1 if FAIL[0] else 0


if __name__ == '__main__':
    sys.exit(main())
