import argparse
import json
import subprocess
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

from pikachu_uniforce.report_catalog import (
  build_catalog,
  consolidate_pages,
  missing_links,
)

ROOT = Path(__file__).resolve().parents[2]
BOUNDARY = ROOT / "logs/rsl_rl/pikachu_v038/interaction-flat"


def confined(path):
  if not path.resolve().is_relative_to(BOUNDARY.resolve()) or any(
    p.is_symlink() for p in (path, *path.parents)
  ):
    raise ValueError(f"refuse path outside cleanup boundary or through symlink: {path}")


def cleanup_plan():
  plan = []
  for config in sorted(BOUNDARY.glob("*/*/*/config/run.json")):
    run = config.parent.parent
    record = json.loads(config.read_text())
    smoke = run.parent.name == "2-smoke"
    experiment = run.parents[1].name
    if smoke:
      files = [p for p in run.rglob("*") if p.is_file()]
      reason = (
        "已结束的临时管线检查；结论和错误见实验 README、历史任务记录及 operations"
      )
    elif record.get("status") == "completed" and experiment.endswith(
      ("e05", "e06", "e07")
    ):
      names = ["calibration_before.pt"]
      if not experiment.endswith("e07"):
        names.append("calibration_after.pt")
      files = [run / "metrics" / name for name in names]
      reason = "旧力矩/真值速度路线采集张量；新路线重新采集，保留 E07 最终数据及全部离线指标/配置/评估时序"
    else:
      continue
    for path in files:
      confined(path)
      if path.is_file():
        plan.append(
          dict(
            path=str(path.relative_to(ROOT)), bytes=path.stat().st_size, reason=reason
          )
        )
  return plan


def require_idle():
  state = subprocess.run(
    ["systemctl", "--user", "is-active", "pikachu-uniforce.service"],
    capture_output=True,
    text=True,
  )
  if state.stdout.strip() != "inactive":
    raise RuntimeError("training service must be inactive")
  processes = subprocess.check_output(["ps", "-eo", "args="], text=True)
  for line in processes.splitlines():
    if any(
      f"-m pikachu_uniforce.{name}" in line
      for name in ("train", "calibrate", "supervisor")
    ):
      raise RuntimeError(f"training/calibration still running: {line}")


def main():
  parser = argparse.ArgumentParser()
  parser.add_argument(
    "--apply", action="store_true", help="apply cleanup and HTML consolidation"
  )
  args = parser.parse_args()
  require_idle()
  plan = cleanup_plan()
  timestamp = datetime.now(ZoneInfo("Asia/Shanghai")).strftime("%Y%m%d_%H%M%S")
  manifest = ROOT / f"logs/operations/history_archive_{timestamp}.json"
  record = dict(
    status="planned",
    boundary=str(BOUNDARY.relative_to(ROOT)),
    files=plan,
    total_bytes=sum(p["bytes"] for p in plan),
    retained="all pilot policies/estimators/configs/evaluation CSV+JSON/videos/curves; E07 calibration_after.pt",
    limitation="removed calibration tensors require recollection to repeat old estimator fitting",
    migrations=[],
    deleted_files=[],
  )

  def save():
    manifest.parent.mkdir(parents=True, exist_ok=True)
    manifest.write_text(json.dumps(record, ensure_ascii=False, indent=2) + "\n")

  save()
  if args.apply:
    for entry in plan:
      path = ROOT / entry["path"]
      confined(path)
      if path.stat().st_size != entry["bytes"]:
        raise RuntimeError(f"target changed after plan: {path}")
    record["status"] = "applying"
    save()
    for entry in plan:
      (ROOT / entry["path"]).unlink()
      record["deleted_files"].append(entry["path"])
    save()
    for experiment in sorted(BOUNDARY.glob("force-follow-*")):
      affected = [p for p in plan if (ROOT / p["path"]).is_relative_to(experiment)]
      if affected:
        note = (
          f"\n\n2026-12-14 日志整理：清理 {len(affected)} 个旧采集/临时检查文件，"
          f"{sum(p['bytes'] for p in affected)} 字节。全部 pilot 模型、配置、评估 CSV/JSON、视频和曲线保留。"
          f"精确清单：{manifest.relative_to(ROOT)}。删除的旧估计器采集张量需重新采集才能复做离线训练；"
          "E07 calibration_after.pt 保留供诊断。新实现计划见 docs/unifp_history_plan.md。\n"
        )
        with (experiment / "README.md").open("a") as f:
          f.write(note)
        smoke = experiment / "2-smoke"
        if smoke.exists():
          for directory in sorted(
            (p for p in smoke.rglob("*") if p.is_dir()),
            key=lambda p: len(p.parts),
            reverse=True,
          ):
            confined(directory)
            if not any(directory.iterdir()):
              directory.rmdir()
          if not any(smoke.iterdir()):
            smoke.rmdir()
        for run in experiment.glob("3-pilot/*"):
          if any((ROOT / p["path"]).is_relative_to(run) for p in affected):
            with (run / "README.md").open("a") as f:
              f.write(note)
    for config in sorted(BOUNDARY.glob("*/3-pilot/*/config/run.json")):
      run = config.parent.parent
      confined(run)
      record["migrations"].extend(consolidate_pages(run))
    record["catalog"] = str(build_catalog(BOUNDARY).relative_to(ROOT))
    record["missing_links"] = missing_links(BOUNDARY)
    record["status"] = (
      "applied" if not record["missing_links"] else "applied_with_missing_links"
    )
    save()
    if record["missing_links"]:
      raise RuntimeError(f"report links require repair; see {manifest}")
  print(
    json.dumps(
      dict(
        manifest=str(manifest),
        files=len(plan),
        bytes=record["total_bytes"],
        status=record["status"],
      ),
      ensure_ascii=False,
    )
  )


if __name__ == "__main__":
  main()
