"""Small PPO posture corrections on the unchanged V038 crawl interface."""

import json
import math
from dataclasses import dataclass, fields
from pathlib import Path

import torch

from mjlab.managers import EventTermCfg, RewardTermCfg, SceneEntityCfg
from mjlab.rl import RslRlOnPolicyRunnerCfg
from mjlab.tasks.velocity.mdp import UniformVelocityCommandCfg
from mjlab.tasks.velocity.rl import VelocityOnPolicyRunner

from ._baseline.head.env_cfgs import CRAWL_OMNI_VELOCITY_STAGES
from ._baseline.head.mdp import foot_flat
from .env_cfgs import pikachu_v038_crawl_env_cfg
from .rl_cfg import v038_scratch_ppo_cfg
from .robot import CRAWL_POSE

ROOT = Path(__file__).resolve().parents[6]
TASK_ID = "Mjlab-Velocity-Flat-Pikachu-V038-Crawl-Posture-Refine"
EXPERIMENT = "crawl-posture-refine-e03-23dof"
PARENT = ROOT / (
  "pre_train/rsl_rl/pikachu_v038/pilot/velocity-flat/"
  "crawl-scratch-e01-23dof/E01-R01-26-11-27/model_2999.pt"
)
SHOULDERS = (
  "left_arm_roll_joint",
  "right_arm_roll_joint",
  "left_arm_yaw_joint",
  "right_arm_yaw_joint",
)
TAIL = ("tail_pitch_joint", "tail_yaw_joint")


def shaping_scale(env, warmup_updates=500):
  return min(max(env.common_step_counter / (24 * warmup_updates), 0.0), 1.0)


def window_error(position, target, tolerance, scale):
  return ((position - target).abs() - tolerance).clamp_min(0.0) / scale


class LandingFlat(foot_flat):
  def __call__(
    self,
    env,
    tolerance_deg=5.0,
    scale_deg=15.0,
    entity_name="robot",
    contact_gap_m: float | None = 0.008,
    warmup_updates=500,
  ):
    cost = super().__call__(env, tolerance_deg, scale_deg, entity_name, contact_gap_m)
    return cost.clamp_max(4.0) * shaping_scale(env, warmup_updates)


def forearm_posture(
  env,
  asset_cfg,
  target,
  tolerance=math.pi / 36,
  scale=math.pi / 18,
  warmup_updates=500,
):
  data = env.scene[asset_cfg.name].data
  position = data.joint_pos[:, asset_cfg.joint_ids]
  error = window_error(position, position.new_tensor(target), tolerance, scale)
  speed_excess = (data.joint_vel[:, asset_cfg.joint_ids].abs() - 1.0).clamp_min(0)
  cost = torch.log1p(
    error.square().mean(-1) + 0.1 * (speed_excess / 2).square().mean(-1)
  )
  return cost * shaping_scale(env, warmup_updates)


def tail_speed(env, asset_cfg, free_speed=0.8, scale=1.0, warmup_updates=500):
  speed = env.scene[asset_cfg.name].data.joint_vel[:, asset_cfg.joint_ids]
  excess = (speed.abs() - free_speed).clamp_min(0) / scale
  return torch.log1p(excess.square().mean(-1)) * shaping_scale(env, warmup_updates)


def gentle_push(env, env_ids):
  robot = env.scene["robot"]
  if env_ids is None:
    env_ids = torch.arange(env.num_envs, device=env.device)
  scale = 0.02 + 0.04 * min(env.common_step_counter / (1500 * 24), 1.0)
  velocity = robot.data.root_link_vel_w[env_ids].clone()
  velocity[:, :2] += (torch.rand((len(env_ids), 2), device=env.device) * 2 - 1) * scale
  velocity[:, 5] += (torch.rand(len(env_ids), device=env.device) * 2 - 1) * (3 * scale)
  robot.write_root_link_velocity_to_sim(velocity, env_ids=env_ids)


def posture_refine_env_cfg(play=False):
  cfg = pikachu_v038_crawl_env_cfg(play)
  final = CRAWL_OMNI_VELOCITY_STAGES[-1]
  command = cfg.commands["twist"]
  assert isinstance(command, UniformVelocityCommandCfg)
  for name in ("lin_vel_x", "lin_vel_y", "ang_vel_z"):
    setattr(command.ranges, name, final[name])
  cfg.curriculum.pop("command_vel", None)
  cfg.rewards["landing_flat_refine"] = RewardTermCfg(
    func=LandingFlat,
    weight=-0.20,
    params={
      "tolerance_deg": 5.0,
      "scale_deg": 15.0,
      "contact_gap_m": 0.008,
      "warmup_updates": 500,
    },
  )
  cfg.rewards["forearm_refine"] = RewardTermCfg(
    func=forearm_posture,
    weight=-0.15,
    params={
      "asset_cfg": SceneEntityCfg("robot", joint_names=SHOULDERS, preserve_order=True),
      "target": tuple(CRAWL_POSE[name] for name in SHOULDERS),
    },
  )
  cfg.rewards["tail_speed_refine"] = RewardTermCfg(
    func=tail_speed,
    weight=-0.08,
    params={
      "asset_cfg": SceneEntityCfg("robot", joint_names=TAIL, preserve_order=True)
    },
  )
  if not play:
    cfg.events["posture_refine_push"] = EventTermCfg(
      func=gentle_push,
      mode="interval",
      interval_range_s=(3.0, 6.0),
    )
  return cfg


@dataclass
class PostureRefineCfg(RslRlOnPolicyRunnerCfg):
  source_checkpoint: str = str(PARENT)
  source_sha256: str = (
    "d3afbea063615e96020b7fa34562b786a6f3a3bdeb11b44d7b1ca5ccfbd7cd46"
  )


def posture_refine_rl_cfg():
  base = v038_scratch_ppo_cfg("crawl")
  cfg = PostureRefineCfg(
    **{f.name: getattr(base, f.name) for f in fields(RslRlOnPolicyRunnerCfg)}
  )
  cfg.algorithm.learning_rate = 1.0e-5
  cfg.algorithm.schedule = "fixed"
  cfg.algorithm.clip_param = 0.1
  cfg.algorithm.entropy_coef = 0.001
  cfg.max_iterations = 3000
  cfg.save_interval = 750
  cfg.experiment_name = f"pikachu_v038/velocity-flat/{EXPERIMENT}"
  cfg.wandb_project = "pikachu-v038-crawl-posture-refine"
  cfg.wandb_tags = ("v038", "crawl", "pilot-finetune", "posture-refine", "23-dof")
  return cfg


class PostureRefineRunner(VelocityOnPolicyRunner):
  def __init__(self, env, train_cfg, log_dir=None, device="cpu", **kwargs):
    parent = Path(train_cfg.pop("source_checkpoint"))
    train_cfg.pop("source_sha256")
    resume = train_cfg.get("resume", False)
    super().__init__(env, train_cfg, log_dir, device, **kwargs)
    if log_dir is None or resume:
      return
    self.load(
      str(parent),
      load_cfg={
        "actor": True,
        "critic": True,
        "optimizer": False,
        "iteration": False,
      },
      map_location=device,
    )
    self.env.unwrapped.common_step_counter = 0
    self.current_learning_iteration = 0
    loaded = torch.load(parent, map_location="cpu", weights_only=False)
    for group, model in (
      ("actor_state_dict", self.alg._raw_actor),
      ("critic_state_dict", self.alg._raw_critic),
    ):
      state = model.state_dict()
      if state.keys() != loaded[group].keys() or any(
        not torch.equal(value.cpu(), state[name].detach().cpu())
        for name, value in loaded[group].items()
      ):
        raise RuntimeError(f"pilot warm start changed {group}")
    if self.alg.optimizer.state:
      raise RuntimeError("posture fine-tune requires a fresh optimizer")
    initial = Path(log_dir) / "checkpoints/model_init.pt"
    self.save(
      str(initial), {"parent_iteration": loaded["iter"], "role": "pre-update baseline"}
    )
    record = {
      "parent_checkpoint": str(parent.relative_to(ROOT)),
      "parent_iteration": loaded["iter"],
      "scope": "exact actor, critic, normalizers and std; fresh optimizer; local iteration zero",
      "actor_critic_exact": True,
      "file_hash_policy": "omitted by explicit user instruction",
      "velocity_curriculum": "completed parent final stage; no low-speed restart",
    }
    (Path(log_dir) / "config/initialization.json").write_text(
      json.dumps(record, indent=2) + "\n"
    )
