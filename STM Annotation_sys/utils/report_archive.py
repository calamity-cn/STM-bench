# -*- coding: utf-8 -*-
"""训练报告外部归档：按模型分文件夹保存，每个模型只保留最近 N 次运行。

目录结构（Config.EXTERNAL_REPORTS_DIR，默认 <repo>/reports，
文件夹名与界面可选模型一一对应，沿用 paper_figures_<模型> 命名）：

  paper_figures_gbdt/
      run_20261112_100000/          <- 第 2 次运行（保留）
      run_20261111_180000/          <- 第 1 次运行（保留）
  paper_figures_swin/
      run_20261112_101500/          <- 第 3 次运行（当次，保留）
      run_20261112_090000/          <- 第 2 次运行（保留）
      （第 1 次运行在第 3 次归档时被自动删除）

每个 run 文件夹内容：
  training_report_<时间戳>.html     网页报告（与 data/reports 内的副本相同）
  training_result_<时间戳>.json     结构化训练数据（论文图导出的数据源）
  fig_*.png / *.svg / *.pdf         论文图三件套（matplotlib 可用时；
                                    分类报告表默认跳过）

保留策略：模型文件夹内按 run_ 文件夹名倒序，只保留最近
Config.REPORT_KEEP_RUNS（默认 2）个；只删 run_ 前缀文件夹，
用户手动放进模型文件夹的其他文件一律不动。
"""
import os
import shutil
import subprocess
import sys

from config import Config


def model_key_for(binary: bool, backend: str = None,
                  architecture: str = None) -> str:
    """训练配置 → 模型文件夹 key（二元 GBDT 用 'gbdt'，其余用架构名）。"""
    if binary and (backend or getattr(Config, 'BINARY_MODEL_BACKEND', 'gbdt')
                   ) == 'gbdt':
        return 'gbdt'
    return architecture or 'unknown'


def model_dir_for(model_key: str) -> str:
    """模型 key → 外部归档文件夹路径（paper_figures_<key>）。"""
    return os.path.join(Config.EXTERNAL_REPORTS_DIR,
                        f'paper_figures_{model_key}')


def archive_report(model_key: str, html_path: str,
                   json_path: str = None) -> str:
    """把一次训练的 HTML/JSON/论文图归档到对应模型文件夹的 run_<时间戳>/。

    返回 run 文件夹路径；归档失败抛异常由调用方兜底（不影响训练结果）。
    """
    from utils.training_report import json_path_for

    if not html_path or not os.path.isfile(html_path):
        raise FileNotFoundError(f'报告 HTML 不存在: {html_path}')
    json_path = json_path or json_path_for(html_path)

    run_dir = os.path.join(model_dir_for(model_key),
                           'run_' + _timestamp_now())
    os.makedirs(run_dir, exist_ok=True)

    # 1) HTML + JSON 副本（保留原始文件名，含时间戳便于追溯）
    shutil.copy2(html_path, os.path.join(run_dir, os.path.basename(html_path)))
    if os.path.isfile(json_path):
        shutil.copy2(json_path, os.path.join(run_dir, os.path.basename(json_path)))
    else:
        print(f'归档提示: 未找到结构化 JSON（{json_path}），跳过 JSON 副本')

    # 2) 论文图（PNG/SVG/PDF）：当前解释器没有 matplotlib 时改用
    #    Config.FIGURE_EXPORT_PYTHON 子进程；都不可用则只归档网页报告。
    #    分类报告表（fig_classification_report_*）默认跳过（--report-table
    #    可恢复），数据在 HTML 报告与 JSON 里都有。
    json_in_run = os.path.join(run_dir, os.path.basename(json_path)) \
        if os.path.isfile(json_path) else None
    if not json_in_run:
        print('归档提示: 无结构化 JSON，跳过论文图导出')
    elif not _export_figures(json_in_run, run_dir):
        print('归档提示: 论文图未导出（缺少可用 matplotlib 解释器或数据不全），'
              '已归档 HTML/JSON')

    # 3) 只保留最近 N 次运行
    removed = prune_runs(model_dir_for(model_key),
                         int(getattr(Config, 'REPORT_KEEP_RUNS', 2) or 0))
    if removed:
        print(f'归档清理: 已删除 {len(removed)} 个更旧的运行文件夹: '
              + ', '.join(os.path.basename(p) for p in removed))
    print(f'报告已归档: {run_dir}')
    return run_dir


def _timestamp_now() -> str:
    import datetime
    # 带毫秒：同一秒内连续两次训练（批量实验）不会合并进同一个 run 文件夹
    return datetime.datetime.now().strftime('%Y%m%d_%H%M%S_%f')[:-3]


def _export_figures(json_path: str, out_dir: str) -> bool:
    """调用论文图导出脚本生成 PNG/SVG/PDF。成功返回 True。"""
    if not json_path:
        return False
    interpreter = _figure_python()
    if not interpreter:
        return False
    script = os.path.join(Config.BASE_DIR, 'scripts',
                          'export_training_report_figures.py')
    if not os.path.isfile(script):
        print(f'归档提示: 找不到导出脚本 {script}')
        return False
    cmd = [interpreter, script, '--json', json_path, '--out', out_dir]
    try:
        result = subprocess.run(
            cmd, capture_output=True, timeout=600,
            env={**os.environ, 'PYTHONIOENCODING': 'utf-8'})
    except (subprocess.TimeoutExpired, OSError) as error:
        print(f'论文图导出失败（不影响归档）: {error}')
        return False
    output = (result.stdout or b'').decode('utf-8', errors='replace')
    if result.returncode != 0:
        err = (result.stderr or b'').decode('utf-8', errors='replace')
        print(f'论文图导出失败（不影响归档）: {err[-300:] or output[-300:]}')
        return False
    for line in output.splitlines():
        if line.strip().startswith(('曲线图', '混淆矩阵', '分类报告表',
                                    '类别分布', '共 ')):
            print('  ' + line.strip())
    return True


def _figure_python() -> str:
    """挑一个带 matplotlib 的解释器：优先当前进程，退回配置的 3.13 主环境。"""
    try:
        import matplotlib  # noqa: F401
        return sys.executable
    except ImportError:
        pass
    candidate = getattr(Config, 'FIGURE_EXPORT_PYTHON', '') or ''
    if candidate and os.path.isfile(candidate):
        return candidate
    return None


def prune_runs(model_dir: str, keep: int) -> list:
    """把模型文件夹里 run_ 前缀的子文件夹裁剪到最近 keep 个，返回删除列表。

    keep <= 0 表示不限量；非 run_ 前缀的文件/文件夹一律不动。
    """
    if keep <= 0 or not os.path.isdir(model_dir):
        return []
    run_dirs = [
        os.path.join(model_dir, name)
        for name in os.listdir(model_dir)
        if name.startswith('run_') and os.path.isdir(os.path.join(model_dir, name))
    ]
    run_dirs.sort(reverse=True)  # 时间戳名字倒序 = 新的在前
    removed = []
    for old_dir in run_dirs[keep:]:
        try:
            shutil.rmtree(old_dir)
            removed.append(old_dir)
        except OSError as error:
            print(f'删除旧运行文件夹失败（跳过）: {old_dir}: {error}')
    return removed
