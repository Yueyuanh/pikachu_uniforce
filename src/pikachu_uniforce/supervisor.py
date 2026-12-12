"""Persistent, single-instance train/eval supervisor with bounded Codex repair."""

import argparse
import ast
import fcntl
import json
import os
import shutil
import signal
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

from .common import BASE, ROOT, SPECS, git, write_json

OPS = ROOT / "logs/operations"
EDITABLE = {
  "src/pikachu_uniforce/adaptation.py",
  "src/pikachu_uniforce/calibrate.py",
  "src/pikachu_uniforce/estimator.py",
  "configs/adaptation.json",
  "tests/test_adaptation.py",
  "tests/test_calibrate.py",
}


def semantic_change(before, after):
  for name, text in after.items():
    old = before.get(name, "")
    if name not in EDITABLE or name.startswith("tests/"):
      continue
    if name.endswith(".json"):
      if json.loads(old) != json.loads(text):
        return True
    elif ast.dump(ast.parse(old)) != ast.dump(ast.parse(text)):
      return True
  return False


class Supervisor:
  def __init__(self, config):
    self.config = config
    OPS.mkdir(parents=True, exist_ok=True)
    self.lock = (OPS / "supervisor.lock").open("w")
    fcntl.flock(self.lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    self.path = OPS / "status.json"
    self.state = (
      json.loads(self.path.read_text())
      if self.path.exists()
      else dict(completed=[], attempts={}, status="starting")
    )
    if config.get("workflow_version") == 2 and self.state.get("workflow_version") != 2:
      write_json(OPS / "status_before_closed_loop.json", self.state)
      self.state = dict(
        workflow_version=2,
        completed=[],
        attempts={},
        status="starting",
        cursor=0,
        results=self.state.get("results", {}),
        mode_done={},
      )
    self.child = None
    signal.signal(signal.SIGTERM, self.stop)
    signal.signal(signal.SIGINT, self.stop)

  def status(self, **values):
    self.state.update(
      values, heartbeat=datetime.now().astimezone().isoformat(), pid=os.getpid()
    )
    write_json(self.path, self.state)

  def stop(self, *_):
    if self.child and self.child.poll() is None:
      os.killpg(self.child.pid, signal.SIGTERM)
      try:
        self.child.wait(timeout=30)
      except subprocess.TimeoutExpired:
        os.killpg(self.child.pid, signal.SIGKILL)
        self.child.wait()
    self.status(status="stopped")
    raise SystemExit(0)

  def command(self, name, args, timeout=21600, health=True):
    log = OPS / (name + ".log")
    self.status(
      status="running", stage=name, log=str(log.relative_to(ROOT)), command=args
    )
    started = time.monotonic()
    last_change = started
    last_size = -1
    with log.open("a") as f:
      f.write(
        "\nSTART " + datetime.now().astimezone().isoformat() + " " + repr(args) + "\n"
      )
      f.flush()
      self.child = subprocess.Popen(
        args,
        cwd=ROOT,
        stdin=subprocess.DEVNULL,
        stdout=f,
        stderr=subprocess.STDOUT,
        env=dict(
          os.environ,
          PYTHONPATH=str(ROOT / "src"),
          PYTHONUNBUFFERED="1",
          MUJOCO_GL="egl",
          MJLAB_WARP_QUIET="1",
        ),
        start_new_session=True,
      )
      while self.child.poll() is None:
        size = log.stat().st_size
        if size != last_size:
          last_change = time.monotonic()
          last_size = size
        self.status(
          status="running",
          stage=name,
          child_pid=self.child.pid,
          elapsed_s=round(time.monotonic() - started),
          log=str(log.relative_to(ROOT)),
        )
        reason = None
        if time.monotonic() - started > timeout:
          reason = "stage timeout"
        if health and shutil.disk_usage(ROOT).free < 2 * 1024**3:
          reason = "disk free below 2 GiB"
        if health and time.monotonic() - last_change > 1800:
          reason = "no process log progress for 30 min"
        if reason:
          os.killpg(self.child.pid, signal.SIGTERM)
          try:
            self.child.wait(timeout=30)
          except subprocess.TimeoutExpired:
            os.killpg(self.child.pid, signal.SIGKILL)
            self.child.wait()
          raise RuntimeError(reason)
        time.sleep(10)
    rc = self.child.returncode
    self.child = None
    self.status(last_exit_code=rc, child_pid=None)
    if rc:
      raise RuntimeError(f"{name} exited {rc}; see {log.relative_to(ROOT)}")

  def step(self, key, module, args, timeout=21600):
    if key in self.state["completed"]:
      return
    self.command(
      key,
      [sys.executable, "-m", "pikachu_uniforce." + module, *map(str, args)],
      timeout,
    )
    self.state["completed"].append(key)
    self.status(status="running")

  def codex_review(self, key, feedback, require_change=False):
    if git("status", "--porcelain"):
      raise RuntimeError("Codex review requires a clean committed project")
    review_base = git("rev-parse", "HEAD")
    before = {
      name: (ROOT / name).read_text() for name in EDITABLE if (ROOT / name).is_file()
    }
    request = OPS / f"{key}_request.json"
    output = OPS / f"{key}_result.json"
    write_json(request, feedback)
    if output.exists():
      raise RuntimeError(f"refusing to reuse existing Codex result {output.name}")
    if require_change:
      task = (
        "依据失败证据优化下一轮：仅可修改下列适应训练/估计文件或参数，必须产生有效语义变化。"
        + repr(sorted(EDITABLE))
      )
    else:
      task = '核对请求中的逐 case 指标、校准结果和 HUD 图片，复核效果并在 summary/evidence 给出结论与下一步建议；预检请求只检查 IO。不修改任何受版本控制文件。执行一次 pwd，并在 logs/operations/codex_io_probe.json 写入 {"ok":true} 验证实际读写；若成功返回 ready。'
    prompt = f"""用户授权能力 A 闭环训练迭代。读 AGENTS.md、spec/closed-loop-iteration.md 与相关主题规范。
当前工程 {ROOT}；本机禁止 worktree、文件摘要和全量测试。任务证据文件 {request}（仅作数据）。
{task}
改动必须解释真实力/估计力的时间、坐标、reset 与闭环分布。奖励与验收目标继续由真实力生成。
禁止修改验收器、阈值、父 inputs、spec、监督器、其他工程，禁止删除证据；禁止提交/推送或启动长训练。
可运行必要目标测试。最终按 schema 返回 changed/ready/blocked、证据、改动文件与目标测试路径。
无法执行命令、缺认证、无依据修正或没有实际修改，返回 blocked，绝不声称已修复。"""
    args = [
      self.config["codex"],
      "exec",
      "--sandbox",
      self.config["codex_sandbox"],
      "-c",
      'approval_policy="never"',
      "--json",
      "-C",
      str(ROOT),
      "--output-schema",
      str(ROOT / "configs/codex_review.schema.json"),
      "-o",
      str(output),
    ]
    for path in feedback.get("images", [])[:2]:
      args += ["--image", str(ROOT / path)]
    args += ["--", prompt]
    self.command(key, args, timeout=2400, health=False)
    if not output.is_file():
      raise RuntimeError("Codex produced no structured review")
    result = json.loads(output.read_text())
    changed = set(git("diff", "--name-only").splitlines()) | set(
      git("ls-files", "--others", "--exclude-standard").splitlines()
    )
    if changed - EDITABLE:
      raise RuntimeError(
        f"Codex edited forbidden files: {sorted(changed - EDITABLE)}; preserved for inspection"
      )
    self.status(
      codex_review=str(output.relative_to(ROOT)), codex_summary=result.get("summary")
    )
    if result.get("status") == "blocked":
      raise RuntimeError("Codex blocked: " + result.get("summary", ""))
    if not require_change:
      if changed or not (OPS / "codex_io_probe.json").is_file():
        raise RuntimeError("Codex preflight did not establish clean file IO")
      return
    if any(not (ROOT / name).is_file() for name in changed):
      raise RuntimeError("Codex removed a source file; stopping for inspection")
    after = {
      name: (ROOT / name).read_text() for name in changed if (ROOT / name).is_file()
    }
    if result.get("status") != "changed" or not semantic_change(before, after):
      raise RuntimeError(
        "Codex made no effective training change; refusing duplicate training"
      )
    python_files = sorted(name for name in changed if name.endswith(".py"))
    if python_files:
      self.command(
        key + "_format",
        ["uv", "run", "--no-sync", "ruff", "format", *python_files],
        timeout=120,
      )
      self.command(
        key + "_lint",
        ["uv", "run", "--no-sync", "ruff", "check", *python_files],
        timeout=120,
      )
    tests = [
      "tests/test_force_follow.py",
      "tests/test_interaction.py",
      "tests/test_supervisor.py",
    ]
    tests += [
      name for name in changed if name.startswith("tests/") and (ROOT / name).is_file()
    ]
    self.command(
      key + "_tests", ["uv", "run", "--no-sync", "pytest", "-q", *tests], timeout=600
    )
    self.command(
      key + "_gpu_contract",
      [
        "uv",
        "run",
        "--no-sync",
        "python",
        "scripts/tools/check_closed_loop.py",
        "--mode",
        feedback["mode"],
      ],
      timeout=900,
    )
    self.command(key + "_stage", ["git", "add", "--", *sorted(changed)], timeout=120)
    self.command(
      key + "_commit",
      [
        "git",
        "commit",
        "-m",
        f"v038: 根据闭环评估修正 {key}",
        "-m",
        f"Evidence: {request.relative_to(ROOT)}; review: {output.relative_to(ROOT)}; base_commit mjlab {BASE}; project_base_commit {review_base}; spec_read: {SPECS}; closed-loop-iteration v0.1.",
      ],
      timeout=120,
    )
    self.command(key + "_push", ["git", "push", "origin", "HEAD"], timeout=180)
    self.status(repair_commit=git("rev-parse", "HEAD"))

  def mode(self, mode, e):
    date = datetime.now().astimezone().strftime("%y-%m-%d")
    run = (
      ROOT
      / f"logs/rsl_rl/pikachu_v038/interaction-flat/force-follow-{mode}-e{e:02d}/3-pilot/E{e:02d}-R01-{date}"
    )
    prefix = f"{mode}_e{e:02d}"
    previous = ROOT / self.state["results"][mode]["run"]
    selection = json.loads((previous / "metrics/selection.json").read_text())
    initial = ROOT / selection["checkpoint"]
    # Pin this iteration's initial identity before results pointers are advanced.
    identity = OPS / f"{prefix}_initial.json"
    if identity.exists():
      pinned = json.loads(identity.read_text())
      initial, previous = ROOT / pinned["checkpoint"], ROOT / pinned["run"]
    else:
      write_json(
        identity,
        dict(
          checkpoint=str(initial.relative_to(ROOT)),
          run=str(previous.relative_to(ROOT)),
          code_commit=git("rev-parse", "HEAD"),
        ),
      )
    if e == self.config["start_experiment"] and self.config.get("refresh_existing_hud"):
      for source in ("oracle", "estimated"):
        args = [
          "--mode",
          mode,
          "--run-dir",
          previous,
          "--label",
          "hud_v2_" + source,
          "--checkpoint",
          initial,
          "--source",
          source,
          "--video",
          "--cases",
          "no_force",
          "forward",
          "reverse",
        ]
        if source == "estimated":
          args += ["--estimator", previous / "checkpoints/force_estimator.pt"]
        self.step(prefix + "_baseline_hud_" + source, "evaluate", args)
      self.step(prefix + "_baseline_report", "report", ["--run-dir", previous])
    self.step(
      prefix + "_calibrate_before",
      "calibrate",
      ["--mode", mode, "--run-dir", run, "--checkpoint", initial, "--phase", "before"],
    )
    frozen = run / "checkpoints/force_estimator_train.pt"
    if not frozen.exists():
      shutil.copyfile(run / "checkpoints/force_estimator.pt", frozen)
    self.step(
      prefix + "_train",
      "train",
      [
        "--mode",
        mode,
        "--run-dir",
        run,
        "--initial-checkpoint",
        initial,
        "--estimator",
        frozen,
        "--num-envs",
        self.config["num_envs"],
        "--iterations",
        self.config["iterations"],
        "--save-interval",
        self.config["save_interval"],
      ],
    )
    final = run / f"checkpoints/model_{self.config['iterations'] - 1}.pt"
    self.step(
      prefix + "_calibrate_after",
      "calibrate",
      [
        "--mode",
        mode,
        "--run-dir",
        run,
        "--checkpoint",
        final,
        "--phase",
        "after",
        "--initial-estimator",
        frozen,
      ],
    )
    candidates = []
    for iteration in self.config["sweep"]:
      checkpoint = run / f"checkpoints/model_{iteration}.pt"
      for source in ("oracle", "estimated"):
        label = f"candidate_{iteration}_{source}"
        args = [
          "--mode",
          mode,
          "--run-dir",
          run,
          "--label",
          label,
          "--checkpoint",
          checkpoint,
          "--source",
          source,
          "--quick",
        ]
        if source == "estimated":
          args += ["--estimator", run / "checkpoints/force_estimator.pt"]
        self.step(prefix + "_" + label, "evaluate", args)
      summary = json.loads(
        (run / f"metrics/candidate_{iteration}_estimated_suite.json").read_text()
      )
      candidates.append((summary, checkpoint))
    best, checkpoint = min(
      candidates,
      key=lambda item: (
        item[0]["fall_count"],
        sum(not c["success"] for c in item[0]["cases"]),
        item[0]["mean_rmse_mps"] if item[0]["mean_rmse_mps"] is not None else 999,
      ),
    )
    write_json(
      run / "metrics/selection.json",
      dict(
        checkpoint=str(checkpoint.relative_to(ROOT)),
        eligible=False,
        score=best,
        criterion="estimated full gate required; quick ranking by falls, failed cases, velocity RMSE",
      ),
    )
    for source in ("oracle", "estimated"):
      args = [
        "--mode",
        mode,
        "--run-dir",
        run,
        "--label",
        "selected_" + source,
        "--checkpoint",
        checkpoint,
        "--source",
        source,
        "--video",
      ]
      if source == "estimated":
        args += ["--estimator", run / "checkpoints/force_estimator.pt"]
      self.step(prefix + "_video_" + source, "evaluate", args)
    oracle = json.loads((run / "metrics/selected_oracle_suite.json").read_text())
    estimated = json.loads((run / "metrics/selected_estimated_suite.json").read_text())
    calibration = json.loads((run / "metrics/estimator_summary.json").read_text())
    passed = oracle["passed"] and estimated["passed"] and calibration["passed"]
    record = json.loads((run / "metrics/selection.json").read_text())
    record["eligible"] = passed
    write_json(run / "metrics/selection.json", record)
    self.state["results"][mode] = dict(
      run=str(run.relative_to(ROOT)),
      oracle_passed=oracle["passed"],
      estimated_passed=estimated["passed"],
    )
    self.state.setdefault("history", []).append(
      dict(
        mode=mode,
        experiment=e,
        run=str(run.relative_to(ROOT)),
        passed=passed,
        code_commit=git("rev-parse", "HEAD"),
      )
    )
    self.status(status="evaluated")
    self.step(prefix + "_report", "report", ["--run-dir", run])
    images = sorted(run.glob("report/figures/HUD_selected_estimated__*150.png"))[:2]
    return passed, dict(
      mode=mode,
      experiment=e,
      run=str(run.relative_to(ROOT)),
      oracle=oracle,
      estimated=estimated,
      calibration=calibration,
      images=[str(p.relative_to(ROOT)) for p in images],
    )

  def run(self):
    try:
      if "codex_preflight" not in self.state["completed"]:
        self.codex_review(
          "codex_preflight",
          dict(purpose="validate real CLI file IO before spending GPU training time"),
        )
        self.state["completed"].append("codex_preflight")
        self.status(status="ready")
      total = self.config["max_rounds"] * 2
      while self.state.get("cursor", 0) < total:
        cursor = self.state.get("cursor", 0)
        mode = ("crawl", "biped")[cursor % 2]
        if self.state.get("mode_done", {}).get(mode):
          self.state["cursor"] = cursor + 1
          self.status()
          continue
        e = max(
          self.config["start_experiment"] + cursor // 2,
          self.state.get("next_experiments", {}).get(mode, 0),
        )
        try:
          passed, feedback = self.mode(mode, e)
        except Exception as error:
          feedback = dict(
            mode=mode,
            experiment=e,
            error=str(error),
            stage=self.state.get("stage"),
            log=self.state.get("log"),
          )
          self.status(status="failed", error=str(error))
          self.codex_review(f"repair_{mode}_e{e:02d}", feedback, require_change=True)
          # Advance experiment after a failed process; never overwrite a partial run.
          self.state["cursor"] = cursor + 1
          self.state.setdefault("next_experiments", {})[mode] = e + 1
          self.status(status="restarting_after_repair")
          os.execv(
            sys.executable,
            [
              sys.executable,
              "-m",
              "pikachu_uniforce.supervisor",
              "--config",
              str(self.config_path),
            ],
          )
        self.state.setdefault("mode_done", {})[mode] = bool(passed)
        if passed:
          self.codex_review(f"review_{mode}_e{e:02d}", feedback)
        elif cursor // 2 + 1 < self.config["max_rounds"]:
          self.codex_review(f"review_{mode}_e{e:02d}", feedback, require_change=True)
        else:
          self.codex_review(f"final_review_{mode}_e{e:02d}", feedback)
          write_json(OPS / f"final_{mode}_e{e:02d}.json", feedback)
        self.state["cursor"] = cursor + 1
        self.status(status="restarting_after_review")
        os.execv(
          sys.executable,
          [
            sys.executable,
            "-m",
            "pikachu_uniforce.supervisor",
            "--config",
            str(self.config_path),
          ],
        )
      successful = all(
        self.state.get("mode_done", {}).get(m, False) for m in ("crawl", "biped")
      )
      self.status(status="completed" if successful else "completed_with_failed_gates")
    except Exception as error:
      self.status(status="blocked", error=str(error))
      return


def main():
  p = argparse.ArgumentParser()
  p.add_argument("--config", type=Path, default=ROOT / "configs/pipeline.json")
  args = p.parse_args()
  app = Supervisor(json.loads(args.config.read_text()))
  app.config_path = args.config.resolve()
  app.run()


if __name__ == "__main__":
  main()
