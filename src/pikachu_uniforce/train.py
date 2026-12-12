import argparse
import json
from dataclasses import asdict
from datetime import datetime
from pathlib import Path

from .common import ROOT, git, make_env, make_runner, runtime, write_json
from .tasks import TASKS, rl_cfg


def main():
  p = argparse.ArgumentParser()
  p.add_argument("--mode", choices=["biped", "crawl"], required=True)
  p.add_argument("--run-dir", type=Path, required=True)
  p.add_argument("--num-envs", type=int, default=2048)
  p.add_argument("--iterations", type=int, default=3000)
  p.add_argument("--save-interval", type=int, default=750)
  p.add_argument("--stage", choices=["2-smoke", "3-pilot"], default="3-pilot")
  p.add_argument("--resume", type=Path)
  p.add_argument("--initial-checkpoint", type=Path)
  p.add_argument("--estimator", type=Path)
  args = p.parse_args()
  if not args.run_dir.resolve().is_relative_to(ROOT / "logs"):
    raise ValueError("all run outputs must stay in project logs/")
  if args.stage == "3-pilot":
    if git("status", "--porcelain"):
      raise RuntimeError("pilot requires clean project commit")
    remote = git("ls-remote", "origin", git("branch", "--show-current")).split()[0]
    if remote != git("rev-parse", "HEAD"):
      raise RuntimeError("pilot commit has not been pushed")
  run = args.run_dir
  if (run / "config/run.json").exists() and args.resume is None:
    raise FileExistsError("refusing to overwrite existing run")
  for sub in [
    "config",
    "checkpoints",
    "tensorboard",
    "metrics",
    "evaluation/video",
    "report/figures",
  ]:
    (run / sub).mkdir(parents=True, exist_ok=True)
  record = dict(
    runtime(),
    task_id=TASKS[args.mode],
    stage=args.stage,
    mode=args.mode,
    num_envs=args.num_envs,
    target_iterations=args.iterations,
    status="initializing",
    source=json.loads((ROOT / "inputs" / args.mode / "source.json").read_text()),
    parent_checkpoint=f"inputs/{args.mode}/parent.pt",
    initial_checkpoint=str(args.initial_checkpoint)
    if args.initial_checkpoint
    else None,
    estimator=str(args.estimator) if args.estimator else None,
    command={
      key: str(value) if isinstance(value, Path) else value
      for key, value in vars(args).items()
    },
    start_time=datetime.now().astimezone().isoformat(),
  )
  write_json(run / "config/run.json", record)
  try:
    recipe = (
      json.loads((ROOT / "configs/adaptation.json").read_text())
      if args.estimator
      else None
    )
    adaptation = (
      dict(
        student_path=args.estimator,
        total_steps=args.iterations * rl_cfg(args.mode).num_steps_per_env,
        recipe=recipe,
        trace_path=run / "metrics/adaptation_trace.csv",
      )
      if recipe
      else None
    )
    env = make_env(args.mode, args.num_envs, adaptation=adaptation)
    runner = make_runner(
      env,
      args.mode,
      run,
      checkpoint=args.initial_checkpoint,
      learning_rate=recipe["learning_rate"] if recipe else None,
    )
    runner.cfg["save_interval"] = args.save_interval
    if args.resume:
      runner.load(str(args.resume), map_location="cuda:0")
    else:
      runner.save(
        str(run / "checkpoints/model_init.pt"),
        {
          "role": "exact initial policy",
          "source": str(
            args.initial_checkpoint or ROOT / "inputs" / args.mode / "parent.pt"
          ),
        },
      )
    from mjlab.utils.os import dump_yaml

    dump_yaml(run / "config/env.yaml", asdict(env.cfg))
    dump_yaml(run / "config/agent.yaml", runner.cfg)
    write_json(
      run / "config/effective_training.json",
      dict(
        iterations=args.iterations,
        num_envs=args.num_envs,
        save_interval=args.save_interval,
        learning_rate=recipe["learning_rate"] if recipe else 3e-5,
        adaptation=recipe,
        optimizer="fresh Adam",
        resume=str(args.resume),
        actor_dimensions=env.observation_manager.group_obs_dim,
        control_dt=env.step_dt,
      ),
    )
    record["status"] = "running"
    write_json(run / "config/run.json", record)
    runner.learn(num_learning_iterations=args.iterations, init_at_random_ep_len=False)
    selected = run / "checkpoints" / f"model_{runner.current_learning_iteration}.pt"
    if not selected.is_file():
      raise FileNotFoundError(selected)
    record.update(
      status="completed",
      last_checkpoint=str(selected.relative_to(run)),
      last_iteration=runner.current_learning_iteration,
      updates_completed=args.iterations,
    )
    env.close()
  except BaseException as error:
    record.update(status="interrupted", error=f"{type(error).__name__}: {error}")
    raise
  finally:
    record["end_time"] = datetime.now().astimezone().isoformat()
    write_json(run / "config/run.json", record)
    (run / "README.md").write_text(
      f"# {TASKS[args.mode]}\n\n状态：{record['status']}。训练行为尚须固定协议评估。\n\nbase_commit: {record['base_commit']}\n\ncode_commit: {record['code_commit']}\n\nspec_read: "
      + ", ".join(record["spec_read"])
      + "\n"
    )

    from .play_records import write_play_instructions

    write_play_instructions(run)


if __name__ == "__main__":
  main()
