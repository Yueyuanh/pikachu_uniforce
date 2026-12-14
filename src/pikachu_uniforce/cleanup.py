"""Explicit manifest cleanup of redundant E02/E03 derivatives within V038 only."""

import argparse
import json
from datetime import datetime
from pathlib import Path

from .common import ROOT, write_json
from .report_catalog import page_dir


def plan_cleanup(root=ROOT):
  boundary = (root / "logs/rsl_rl/pikachu_v038").resolve()
  status = json.loads((root / "logs/operations/status.json").read_text())
  protected = {
    str((root / v["run"]).resolve()) for v in status.get("results", {}).values()
  }
  plan = []
  for config in boundary.glob(
    "interaction-flat/force-follow-*-e0[23]/3-pilot/*/config/run.json"
  ):
    run = config.parent.parent
    if str(run.resolve()) in protected or run.is_symlink():
      continue
    record = json.loads(config.read_text())
    if record.get("status") != "completed":
      continue
    mode = record["mode"]
    canonical_runs = list(
      boundary.glob(f"interaction-flat/force-follow-{mode}-e04/3-pilot/*")
    )
    if len(canonical_runs) != 1:
      continue
    canonical = canonical_runs[0]
    canonical_record = json.loads((canonical / "config/run.json").read_text())
    if record["code_commit"] != canonical_record["code_commit"]:
      continue
    # Compare numeric evidence directly; no binary or file digests.
    comparable = True
    for label in ("selected_oracle", "selected_estimated"):
      a = json.loads((run / f"metrics/{label}_suite.json").read_text())
      b = json.loads((canonical / f"metrics/{label}_suite.json").read_text())
      if a["cases"] != b["cases"]:
        comparable = False
    selection = json.loads((run / "metrics/selection.json").read_text())
    selected_name = Path(selection["checkpoint"]).name
    files = [
      p for p in (run / "checkpoints").glob("model_*.pt") if p.name != selected_name
    ]
    if comparable:
      files += list((run / "evaluation/video").glob("*.mp4"))
    for path in files:
      if (
        path.is_file()
        and not path.is_symlink()
        and path.resolve().is_relative_to(boundary)
      ):
        plan.append(
          dict(
            path=str(path.relative_to(root)),
            bytes=path.stat().st_size,
            canonical_run=str(canonical.relative_to(root)),
            reason="same-code repeated training; nonselected checkpoint or proven identical media; retain raw CSV, configs, selected policy, estimator and all distinct videos",
          )
        )
  return plan


def apply_cleanup(plan, root=ROOT):
  boundary = (root / "logs/rsl_rl/pikachu_v038").resolve()
  for entry in plan:
    path = root / entry["path"]
    if not path.resolve().is_relative_to(boundary) or any(
      p.is_symlink() for p in [path, *path.parents]
    ):
      raise ValueError(f"cleanup path outside allowed tree or through symlink: {path}")
    if path.stat().st_size != entry["bytes"]:
      raise RuntimeError(f"cleanup target changed after plan: {path}")
  for entry in plan:
    (root / entry["path"]).unlink()
  runs = {
    next(p for p in (root / entry["path"]).parents if (p / "config/run.json").exists())
    for entry in plan
  }
  for run in runs:
    canonical = next(
      e["canonical_run"] for e in plan if (root / e["path"]).is_relative_to(run)
    )
    note = f"\n\n2026-12-12 重复产物清理：与 `{canonical}` 同代码的重复训练，仅删去未选中的中间 checkpoint（以及数值证据完全一致的视频）。原始 CSV、配置、选定模型、估计器、遥测及有差异的视频保留；精确清单在 operations。\n"
    with (run / "README.md").open("a") as f:
      f.write(note)
    removed_video = any(
      e["path"].endswith(".mp4") and (root / e["path"]).is_relative_to(run)
      for e in plan
    )
    for html in page_dir(run).glob("*_evaluation.html") if removed_video else []:
      import re

      text = re.sub(
        r"<video\b[^>]*>.*?</video>",
        "<p>重复视频已清理；原始 CSV 与指标保留，视频参见对应 E04。</p>",
        html.read_text(),
        flags=re.S,
      )
      html.write_text(text)
    (run / "evaluation/video/README.md").write_text(note)


def main():
  p = argparse.ArgumentParser()
  p.add_argument("--apply", action="store_true")
  args = p.parse_args()
  plan = plan_cleanup()
  path = (
    ROOT
    / "logs/operations"
    / ("cleanup_" + datetime.now().strftime("%Y%m%d_%H%M%S") + ".json")
  )
  write_json(
    path,
    dict(
      status="planned",
      allowed_boundary="logs/rsl_rl/pikachu_v038",
      files=plan,
      total_bytes=sum(e["bytes"] for e in plan),
    ),
  )
  if args.apply:
    apply_cleanup(plan)
    record = json.loads(path.read_text())
    record["status"] = "applied"
    write_json(path, record)
  print(path, len(plan), sum(e["bytes"] for e in plan))


if __name__ == "__main__":
  main()
