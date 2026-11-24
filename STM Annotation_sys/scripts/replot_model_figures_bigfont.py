# -*- coding: utf-8 -*-
"""用放大字号的样式重渲染五个模型的论文图（不改动原导出脚本）。

原理：import 原导出模块 export_training_report_figures，把其字号常量
FS_LABEL/FS_TICK/FS_LEGEND/FS_ANNO/FS_TABLE 按 FS_SCALE 放大后调用其 main()，
数据仍来自各模型归档的 training_result_*.json（无需重新训练）。

输出：reports/paper_figures_<model>/run_9999_bigfont/
    （run 名以 9999 开头，lexicographic 排序必然排到最后，
      compose_model_figures.py 会自动将其作为最新 run 取用。）

运行：python scripts/replot_model_figures_bigfont.py
可选：--scale 1.6（字号倍率）
"""
import argparse
import importlib.util
import json
import os
import sys

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BASE)

REPORTS = os.path.join(os.path.dirname(BASE), "reports")

#: 模型归档目录 -> 显示名（顺序与 compose_model_figures.py 一致）
MODELS = [
    ("paper_figures_resnet18", "ResNet-18"),
    ("paper_figures_resnet50", "ResNet-50"),
    ("paper_figures_efficientnet_b0", "EfficientNet-B0"),
    ("paper_figures_swin_t", "Swin-T"),
    ("paper_figures_gbdt", "GBDT"),
]

FS_SCALE = 1.6          # 字号倍率
OUT_RUN = "run_9999_bigfont"


def load_export_module():
    path = os.path.join(BASE, "scripts", "export_training_report_figures.py")
    spec = importlib.util.spec_from_file_location("etrf", path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def latest_json(model_dir):
    """该模型所有 run_* 中最新的 training_result_*.json。"""
    best = None
    for run in sorted(os.listdir(model_dir)):
        if not run.startswith("run_"):
            continue
        for f in os.listdir(os.path.join(model_dir, run)):
            if f.startswith("training_result_") and f.endswith(".json"):
                p = os.path.join(model_dir, run, f)
                if best is None or os.path.getmtime(p) > os.path.getmtime(best):
                    best = p
    if best is None:
        raise FileNotFoundError(f"no training_result json under {model_dir}")
    return best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scale", type=float, default=FS_SCALE)
    args = ap.parse_args()

    m = load_export_module()
    # 放大字号常量（模块内部按名字运行时查找，改模块属性即生效）
    m.FS_LABEL = round(24 * args.scale)
    m.FS_TICK = round(20 * args.scale)
    m.FS_LEGEND = round(20 * args.scale)
    m.FS_ANNO = round(18 * args.scale)
    m.FS_TABLE = round(19 * args.scale)
    print(f"font scale x{args.scale}: label={m.FS_LABEL} tick={m.FS_TICK} "
          f"legend={m.FS_LEGEND} anno={m.FS_ANNO} table={m.FS_TABLE}")

    for model_dir_name, _disp in MODELS:
        model_dir = os.path.join(REPORTS, model_dir_name)
        js = latest_json(model_dir)
        out = os.path.join(model_dir, OUT_RUN)
        os.makedirs(out, exist_ok=True)
        sys.argv = ["export", "--json", js, "--out", out]
        print(f"[{model_dir_name}] json={os.path.basename(js)} -> {out}")
        m.main()
    print("done.")


if __name__ == "__main__":
    main()
