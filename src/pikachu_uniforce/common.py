import json
import subprocess
from dataclasses import asdict
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
BASE = "513e1beb17c9c9c8210d5384100a80c956e6e1e2"
SPECS = [
  "agent-defaults.md",
  "training-task.md",
  "training-environment.md",
  "experiment-logging.md",
  "evaluation-report.md",
  "evaluation-curves.md",
  "video-recording.md",
  "pre-train-corpus.md",
  "git-management.md",
  "force-follow.md",
  "closed-loop-iteration.md",
]


def write_json(path, data):
  path = Path(path)
  path.parent.mkdir(parents=True, exist_ok=True)
  tmp = path.with_suffix(path.suffix + ".tmp")
  tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n")
  tmp.replace(path)


def git(*args):
  return subprocess.check_output(["git", "-C", str(ROOT), *args], text=True).strip()


def make_env(
  mode,
  num_envs=1,
  render=False,
  source="oracle",
  estimator_path="",
  seed=42,
  adaptation=None,
):
  from .tasks import FollowEnv, env_cfg

  cfg = env_cfg(
    mode, play=render or num_envs < 32, source=source, estimator_path=estimator_path
  )
  if adaptation is not None:
    from .adaptation import adaptation_env_cfg

    cfg = adaptation_env_cfg(mode, **adaptation)
  cfg.scene.num_envs = num_envs
  cfg.seed = seed
  torch.set_num_threads(4)
  return FollowEnv(cfg, device="cuda:0", render_mode="rgb_array" if render else None)


def make_runner(env, mode, log_dir=None, checkpoint=None, learning_rate=None):
  from mjlab.rl import MjlabOnPolicyRunner, RslRlVecEnvWrapper

  from .tasks import rl_cfg

  cfg = asdict(rl_cfg(mode))
  cfg.update(use_run_layout=True)
  if learning_rate is not None:
    cfg["algorithm"]["learning_rate"] = learning_rate
    cfg["wandb_tags"] = ("ability-a", mode, "estimated-force-curriculum")
  runner = MjlabOnPolicyRunner(
    RslRlVecEnvWrapper(env), cfg, str(log_dir) if log_dir else None, "cuda:0"
  )
  parent = checkpoint or ROOT / "inputs" / mode / "parent.pt"
  runner.load(
    str(parent),
    load_cfg={"actor": True, "critic": True, "optimizer": False, "iteration": False},
    map_location="cuda:0",
  )
  runner.current_learning_iteration = 0
  env.common_step_counter = 0
  return runner


def runtime():
  import mujoco

  return dict(
    torch=torch.__version__,
    cuda=torch.version.cuda,
    mujoco=mujoco.__version__,
    gpu=torch.cuda.get_device_name(),
    code_commit=git("rev-parse", "HEAD"),
    base_commit=BASE,
    spec_read=["spec/" + x for x in SPECS],
    file_hash_policy="omitted by explicit user instruction",
  )
