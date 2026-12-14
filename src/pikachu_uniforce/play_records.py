"""Explicit checkpoint resolution and additive run playback documentation."""

import html
import json
import math
import shlex
from pathlib import Path

import yaml

from .common import ROOT, write_json

START = "<!-- uniforce-play:start -->"
END = "<!-- uniforce-play:end -->"


def load_pretrain_velocity_ranges(mode):
  path = ROOT / "inputs" / mode / "config/env.yaml"
  config = yaml.load(path.read_text(), Loader=yaml.BaseLoader)
  ranges = config["commands"]["twist"]["ranges"]
  result = {}
  for name in ("lin_vel_x", "lin_vel_y", "ang_vel_z"):
    low, high = map(float, ranges[name])
    if not (
      math.isfinite(low) and math.isfinite(high) and low <= 0 <= high and low < high
    ):
      raise ValueError(f"invalid pretrain velocity range {name}: {ranges[name]}")
    result[name] = (low, high)
  return result


def resolve_run(mode, run_dir=None):
  if run_dir is None:
    status = json.loads((ROOT / "logs/operations/status.json").read_text())
    run_dir = ROOT / status["results"][mode]["run"]
  run = Path(run_dir).resolve()
  if not run.is_relative_to(ROOT / "logs"):
    raise ValueError("run must be within this project logs/")
  record = json.loads((run / "config/run.json").read_text())
  if record["mode"] != mode:
    raise ValueError("run posture does not match --mode")
  return run


def resolve_checkpoint(run, checkpoint=None):
  if checkpoint is not None:
    path = run / "checkpoints" / checkpoint
  elif (run / "metrics/selection.json").is_file():
    path = ROOT / json.loads((run / "metrics/selection.json").read_text())["checkpoint"]
  else:
    record = json.loads((run / "config/run.json").read_text())
    path = run / record["last_checkpoint"]
  path = path.resolve()
  if not path.is_relative_to(run / "checkpoints") or not path.is_file():
    raise ValueError(f"checkpoint missing or outside selected run: {path}")
  return path


def write_play_instructions(run):
  run = Path(run).resolve()
  record = json.loads((run / "config/run.json").read_text())
  if not record.get("last_checkpoint"):
    return False
  mode = record["mode"]
  checkpoint = resolve_checkpoint(run)
  estimator = run / "checkpoints/force_estimator.pt"
  command = (
    "PYTHONPATH=src uv run --no-sync python -m pikachu_uniforce.play "
    f"--mode {mode} --run-dir {shlex.quote(str(run.relative_to(ROOT)))} "
    f"--checkpoint {shlex.quote(checkpoint.name)} --port {8080 if mode == 'crawl' else 8081}"
  )
  selected = (
    json.loads((run / "metrics/selection.json").read_text())
    if (run / "metrics/selection.json").exists()
    else {}
  )
  block = (
    f"{START}\n## 交互播放（2026-12-12）\n\n"
    f"在本工程根目录执行，选定 checkpoint：`{checkpoint.name}`。候选资格：`{selected.get('eligible', False)}`。\n\n"
    f"```bash\n{command} --source oracle\n```\n\n"
  )
  if estimator.exists():
    block += f"估计器输入启动：\n\n```bash\n{command} --source estimated\n```\n\n"
  block += (
    "浏览器打开程序显示的地址。机器人表面左键拖动施力，松开清零；空白处拖动旋转相机。"
    "侧栏默认 vx/vy 与最终目标按父模型 config/env.yaml 的命令范围限幅；可调默认 vx/vy，设 vx=0.10 m/s 后反向拖动可测试阻挡；默认速度归零可恢复跟随外力。侧栏切换真实力/估计力，查看施加力/估计力大小（N）、求解的水平目标速度大小与实际速度（m/s）；可暂停、重置、选择同 run 的 checkpoint。"
    "两种力都先经过同一导纳，再形成行走网络的速度输入。\n\n"
    "该播放用于交互诊断，训练/评估原始结果保留。估计器按躯干挂点训练，其他部位属于泛化测试。"
    "新会话 CSV 在 `metrics/play_*.csv`，事件与元数据在 `evaluation/play/`。\n" + END
  )
  p = run / "README.md"
  previous = p.read_text() if p.exists() else f"# {run.name}\n"
  if START in previous:
    previous = (
      previous[: previous.index(START)] + previous[previous.index(END) + len(END) :]
    )
  p.write_text(previous.rstrip() + "\n\n" + block + "\n")
  write_json(
    run / "config/play.json",
    dict(
      mode=mode,
      checkpoint=str(checkpoint.relative_to(run)),
      estimator=str(estimator.relative_to(run)) if estimator.exists() else None,
      oracle_command=command + " --source oracle",
      estimated_command=command + " --source estimated" if estimator.exists() else None,
    ),
  )
  from .report_catalog import page_dir, write_page

  write_page(
    run,
    "play.html",
    '<!doctype html><meta charset="utf-8"><title>Viser 播放</title>'
    "<style>body{font:16px system-ui;max-width:1000px;margin:40px auto}pre{white-space:pre-wrap;background:#eee;padding:20px}</style>"
    "<h1>Viser 交互播放</h1><p>在 pikachu_uniforce 根目录运行下面命令，然后打开终端显示的本机地址。</p><pre>"
    + html.escape(command + " --source oracle")
    + "</pre><p>鼠标拖动机器人表面施力；侧栏设置默认 vx/vy 测试阻挡，切换真实力/估计力、暂停、重置和选择权重。显示力大小（N）、默认速度、外力速度变化、最终目标和实际速度（m/s）。</p>",
  )
  index = page_dir(run) / "index.html"
  if index.exists() and 'href="play.html"' not in index.read_text():
    index.write_text(
      index.read_text() + '\n<p><a href="play.html">交互播放说明（Viser）</a></p>\n'
    )
  return True
