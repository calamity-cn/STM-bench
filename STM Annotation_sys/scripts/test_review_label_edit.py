# -*- coding: utf-8 -*-
"""复核窗口「勾选/取消问题标签后保存」离屏回归测试。

用法（GUI 环境）:
  QT_QPA_PLATFORM=offscreen python ^
      "scripts/test_review_label_edit.py"

覆盖:
  T1 失败结果过滤 / 坏图标签预勾选 / 预览文案
  T2 追加标签后保存 → 主标签+bad_categories 落盘
  T3 坏图清空标签三态: Cancel→留在本张不落盘; Yes→存为好图片; No→存为不确定
  T4 好图片/不确定 预测直接保存（且保留旧 json 附加字段）
  T5 删除标注（旧标注先存在 → 删除后无文件）
  T6 保存/删除计数
沙盒用唯一名 _sbx_*，测试结束不做清理（宿主 safe-delete 会刷屏卡死）。
"""
import os
import sys
import json
import time

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BASE)
os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')

from PyQt5.QtWidgets import QApplication, QMessageBox

from config import Config

# ---- 沙盒：重定向数据目录（唯一名，不复用不清理） ----
SBX = os.path.join(Config.BASE_DIR, '_sbx_%s' % time.strftime('%H%M%S'))
os.makedirs(SBX, exist_ok=True)
Config.IMAGE_DIR = SBX        # DataLoader 在实例化时读取
Config.JSON_DIR = SBX
Config.ANNOTATION_DIR = SBX
ANN = SBX                     # 标注 json 落点

# ---- 打桩：离屏下弹窗会卡死 ----
QBOX = {'question': None, 'info': None, 'warn': None}
QMessageBox.question = staticmethod(lambda *a, **k: QBOX['question'])
QMessageBox.information = staticmethod(lambda *a, **k: QBOX['info'])
QMessageBox.warning = staticmethod(lambda *a, **k: QBOX['warn'])

app = QApplication.instance() or QApplication(sys.argv)

from views.widgets.auto_label_dialog import AutoLabelReviewDialog

RESULTS = [
    {'status': 'success', 'image': 'img_blur.png', 'label': '图像模糊',
     'confidence': 0.90, 'bad_categories': ['图像模糊']},
    {'status': 'success', 'image': 'img_unstable.png', 'label': '不稳定',
     'confidence': 0.80, 'bad_categories': ['不稳定']},
    {'status': 'success', 'image': 'img_good.png', 'label': '好图片',
     'confidence': 0.95, 'bad_categories': []},
    {'status': 'success', 'image': 'img_uncertain.png', 'label': '不确定',
     'confidence': 0.70, 'bad_categories': []},
    {'status': 'train_failed', 'image': '', 'message': 'should be skipped'},
]

# img_good 预置旧标注（含附加字段），验证保存合并不丢字段
# 注意：标注 json 命名 = {图片全名}.json（如 img_good.png.json）
with open(os.path.join(ANN, 'img_good.png.json'), 'w', encoding='utf-8') as f:
    json.dump({'image': 'img_good.png', 'label': '未分类',
               'instrument': 'STM-X'}, f, ensure_ascii=False)

PASS_COUNT = [0]
FAIL_COUNT = [0]


def check(name, cond, detail=''):
    if cond:
        PASS_COUNT[0] += 1
        print('[PASS] %s' % name)
    else:
        FAIL_COUNT[0] += 1
        print('[FAIL] %s  %s' % (name, detail))


def read_json(image_name):
    """按 {图片全名}.json 命名读取标注"""
    p = os.path.join(ANN, image_name + '.json')
    if not os.path.isfile(p):
        return None
    with open(p, 'r', encoding='utf-8') as f:
        return json.load(f)


# ---------- T1: 过滤 / 预勾选 / 预览 ----------
dlg = AutoLabelReviewDialog(RESULTS)
dlg.hide()
check('T1a 失败结果被过滤', len(dlg.results) == 4, str(len(dlg.results)))
check('T1b 图像模糊预勾选', dlg.current_cats() == ['图像模糊'],
      str(dlg.current_cats()))
check('T1c 预览文案',
      dlg.save_preview.text() == '将保存为: 问题图片（图像模糊）',
      dlg.save_preview.text())
check('T1d 按钮存在', hasattr(dlg, 'save_btn') and hasattr(dlg, 'delete_btn'))

# ---------- T2: 追加标签后保存 ----------
dlg.tag_buttons['不稳定'].setChecked(True)
check('T2a 预览更新',
      dlg.save_preview.text() == '将保存为: 问题图片（图像模糊+不稳定）',
      dlg.save_preview.text())
dlg.on_save()
ann = read_json('img_blur.png')
check('T2b 主标签=图像模糊', bool(ann) and ann.get('label') == '图像模糊',
      str(ann))
check('T2c bad_categories 两项',
      bool(ann) and ann.get('bad_categories') == ['图像模糊', '不稳定'],
      str(ann))
check('T2d 计数+前进',
      dlg.saved_count == 1 and dlg.index == 1 and dlg.deleted_count == 0)

# ---------- T3: 坏图清空标签三态 ----------
dlg.tag_buttons['图像模糊'].setChecked(False)
dlg.tag_buttons['不稳定'].setChecked(False)
check('T3a1 预览警示', '未勾选' in dlg.save_preview.text(),
      dlg.save_preview.text())
check('T3a2 当前在 img_unstable',
      dlg.results[dlg.index]['image'] == 'img_unstable.png',
      str(dlg.results[dlg.index]))
# T3a Cancel → 留在本张、不落盘
QBOX['question'] = QMessageBox.Cancel
dlg.on_save()
check('T3a3 未前进', dlg.index == 1)
check('T3a4 未落盘', read_json('img_unstable.png') is None)
# T3b Yes → 保存为好图片
QBOX['question'] = QMessageBox.Yes
dlg.on_save()
ann = read_json('img_unstable.png')
check('T3b1 存为好图片',
      bool(ann) and ann.get('label') == '好图片'
      and ann.get('bad_categories') == [], str(ann))
check('T3b2 前进到 img_good', dlg.index == 2 and dlg.saved_count == 2)
# T3c No → 保存为不确定（新会话验证，覆盖 T2 写入的旧标注）
dlg2 = AutoLabelReviewDialog(RESULTS[:2])
dlg2.hide()
dlg2.tag_buttons['图像模糊'].setChecked(False)
QBOX['question'] = QMessageBox.No
dlg2.on_save()
ann = read_json('img_blur.png')
check('T3c1 存为不确定',
      bool(ann) and ann.get('label') == '不确定'
      and ann.get('bad_categories') == [], str(ann))

# ---------- T4: 好图片 / 不确定 直接保存 ----------
check('T4a 预览=好图片', dlg.save_preview.text() == '将保存为: 好图片',
      dlg.save_preview.text())
dlg.on_save()
ann = read_json('img_good.png')
check('T4b 保存好图片', bool(ann) and ann.get('label') == '好图片', str(ann))
check('T4c 旧附加字段保留', bool(ann) and ann.get('instrument') == 'STM-X',
      str(ann))
check('T4d 前进到 img_uncertain', dlg.index == 3)
check('T4e 预览=不确定', dlg.save_preview.text() == '将保存为: 不确定',
      dlg.save_preview.text())
dlg.on_save()
ann = read_json('img_uncertain.png')
check('T4f 保存不确定', bool(ann) and ann.get('label') == '不确定', str(ann))

# ---------- T5: 删除标注（旧标注先存在） ----------
dlg3 = AutoLabelReviewDialog([RESULTS[0]])
dlg3.hide()
check('T5a 删除前 json 存在', read_json('img_blur.png') is not None)
dlg3.on_delete()
check('T5b 删除后 json 不存在', read_json('img_blur.png') is None)
check('T5c 计数', dlg3.deleted_count == 1 and dlg3.saved_count == 0)
check('T5d 走到汇总(accepted)', dlg3.result() == 1)  # QDialog.Accepted

# ---------- T6: 汇总计数 ----------
check('T6a 保存计数=4', dlg.saved_count == 4, str(dlg.saved_count))
check('T6b 删除计数=0', dlg.deleted_count == 0, str(dlg.deleted_count))

print('')
print('==== PASS %d / FAIL %d ====' % (PASS_COUNT[0], FAIL_COUNT[0]))
print('sandbox: %s' % SBX)
sys.exit(1 if FAIL_COUNT[0] else 0)
