"""V0375 biped recipe on the aligned V038 asset and deployment default pose."""

import copy
import hashlib
import json
from functools import lru_cache
from pathlib import Path

import mujoco
import numpy as np

from mjlab.asset_zoo.robots.pikachu.pikachu_v038_constants import (
  CRAWL_BASE_QUAT,
  POLICY_ACTION_JOINT_NAMES,
  V037_TO_V038_OFFSET,
  get_spec,
)
from mjlab.entity import EntityCfg
from mjlab.tasks.velocity.config.pikachu_v038._baseline.tail.env_cfgs import (
  pikachu_v0375_biped_transfer_env_cfg,
  pikachu_v0375_crawl_reverse_sym_env_cfg,
)

from .env_cfgs import _add_arm_leg_collision_guard, _replace_telemetry
from .rl_cfg import v038_biped_ppo_cfg, v038_crawl_ppo_cfg
from .robot import biped_robot_cfg, crawl_robot_cfg, crawl_spec
from .runner import V038ActorTransferRunner

TASK_ID = "Mjlab-Velocity-Flat-Pikachu-V038-Biped-V0375-Baseline"
EXPERIMENT = "biped-v0375-baseline-e04-23dof"
CRAWL_TASK_ID = "Mjlab-Velocity-Flat-Pikachu-V038-Crawl-V0375-Baseline"
CRAWL_EXPERIMENT = "crawl-v0375-baseline-e02-23dof"


def deployment_pose(mode="biped"):
  pose = dict.fromkeys(POLICY_ACTION_JOINT_NAMES, 0.0)
  pose.update(
    left_arm_roll_joint=-0.9250245035569946, right_arm_roll_joint=0.9250245035569946
  )
  if mode == "crawl":
    # Exact source-controller defaults, before the CAD-zero conversion.
    left = dict(
      arm_pitch=1.9616910080494938,
      arm_roll=-1.4835298641951802,
      arm_yaw=1.5707963267948966,
      elbow=0.0,
      hip_pitch=1.327922,
      hip_roll=-0.018688,
      hip_yaw=-0.066052,
      knee=0.278583,
      ankle=-0.34906585039886584,
    )
    for part, value in left.items():
      pose[f"left_{part}_joint"] = value
      pose[f"right_{part}_joint"] = -value
    pose["head_pitch_joint"] = -0.7853981633974483
    pose["tail_pitch_joint"] = -2.007128639793479
  elif mode != "biped":
    raise ValueError(mode)
  for name, offset in V037_TO_V038_OFFSET.items():
    pose[name] += offset
  return pose


@lru_cache(maxsize=2)
def calibrated_height(mode="biped"):
  """Find the actual V038 foot mesh floor for the transferred default pose."""
  model = (get_spec() if mode == "biped" else crawl_spec()).compile()
  data = mujoco.MjData(model)
  data.qpos[3:7] = (1.0, 0.0, 0.0, 0.0) if mode == "biped" else CRAWL_BASE_QUAT
  for name, value in deployment_pose(mode).items():
    data.qpos[model.joint(name).qposadr[0]] = value
  mujoco.mj_forward(model, data)
  minima = []
  supports = [f"{side}_ankle_link_visual" for side in ("left", "right")]
  if mode == "crawl":
    supports += [f"{side}_elbow_link_visual" for side in ("left", "right")]
    supports += ["tail_pitch_link_visual", "tail_yaw_link_visual"]
  for name in supports:
    geom = model.geom(name)
    mesh_id = geom.dataid[0]
    start = model.mesh_vertadr[mesh_id]
    count = model.mesh_vertnum[mesh_id]
    vertices = model.mesh_vert[start : start + count]
    world = vertices @ data.geom_xmat[geom.id].reshape(3, 3).T + data.geom_xpos[geom.id]
    minima.append(float(world[:, 2].min()))
  return -min(minima)


def baseline_env_cfg(play=False, mode="biped"):
  # Frozen V038-local copy of the source V0375 recipe. No E03 low-speed
  # resampling/progress-deficit overrides from the failed scratch experiment.
  cfg = (
    pikachu_v0375_biped_transfer_env_cfg
    if mode == "biped"
    else pikachu_v0375_crawl_reverse_sym_env_cfg
  )(play=play)
  robot = biped_robot_cfg() if mode == "biped" else crawl_robot_cfg()
  robot.init_state = EntityCfg.InitialStateCfg(
    pos=(0, 0, calibrated_height(mode) + 0.003),
    rot=(1.0, 0.0, 0.0, 0.0) if mode == "biped" else CRAWL_BASE_QUAT,
    joint_pos=deployment_pose(mode),
    joint_vel={".*": 0.0},
  )
  cfg.scene.entities = {"robot": robot}
  if "base_height" in cfg.rewards:
    cfg.rewards["base_height"].params["target_height"] = calibrated_height(mode)
  if mode == "crawl":
    # Observe interference for the fixed evaluator without changing source rewards/termination.
    _add_arm_leg_collision_guard(cfg)
    cfg.rewards.pop("arm_leg_interference")
    cfg.terminations.pop("arm_leg_interference")
  _replace_telemetry(cfg)
  return cfg


def baseline_rl_cfg(mode="biped"):
  cfg = copy.deepcopy(v038_biped_ppo_cfg() if mode == "biped" else v038_crawl_ppo_cfg())
  cfg.experiment_name = (
    f"pikachu_v038/velocity-flat/{EXPERIMENT if mode == 'biped' else CRAWL_EXPERIMENT}"
  )
  cfg.wandb_project = f"pikachu-v038-velocity-{mode}-v0375-baseline"
  cfg.wandb_tags = (
    "v038",
    mode,
    "v0375-recipe",
    "deployment-zero-offset",
    "actor-transfer",
    "23-dof",
  )
  cfg.algorithm.symmetry_cfg["data_augmentation_func"] = (
    "mjlab.tasks.velocity.config.pikachu_v038.v0375_symmetry:pikachu_v038_baseline_data_augmentation"
  )
  if mode == "crawl":
    cfg.algorithm.symmetry_cfg = None  # source pre_train agent.yaml: no augmentation
  return cfg


class V038BaselineRunner(V038ActorTransferRunner):
  def __init__(self, env, train_cfg, log_dir=None, device="cpu", **kwargs):
    mode = "crawl" if "/crawl-" in train_cfg.get("experiment_name", "") else "biped"
    source = Path(train_cfg["source_checkpoint"])
    super().__init__(env, train_cfg, log_dir, device, **kwargs)
    if log_dir is None:
      return
    import torch

    checkpoint = torch.load(source, map_location=device, weights_only=False)
    self.alg._raw_critic.load_state_dict(checkpoint["critic_state_dict"], strict=True)
    from mjlab.sim2sim.config import BIPED, CRAWL
    from mjlab.sim2sim.controllers import build_controller_specs

    raw = env.unwrapped
    action = raw.action_manager.get_term("joint_pos")
    spec = build_controller_specs(version="v038")[BIPED if mode == "biped" else CRAWL]
    actual_default = raw.scene["robot"].data.default_joint_pos[0].detach().cpu().numpy()
    actual_scale = action._scale.detach().cpu().numpy().reshape(-1)
    if actual_scale.size != 23:
      actual_scale = action._scale[0].detach().cpu().numpy()
    if tuple(action.target_names) != spec.joint_names:
      raise ValueError("deployment joint order mismatch")
    np.testing.assert_allclose(actual_default, spec.default_joint_pos, atol=1e-6)
    np.testing.assert_allclose(actual_scale, spec.action_scale, atol=1e-6)
    # Save the transferred actor BEFORE any PPO update, including its normalizer
    # and exploration std. It is a comparison baseline, never a selection candidate.
    initial = Path(log_dir) / "checkpoints/model_init.pt"
    self.save(str(initial), {"role": "transferred actor before any update"})
    state = self.alg._raw_actor.state_dict()
    contract = {
      "mapping": "q_v038=q_v0375+CAD_zero_offset; relative joint observations and action scales unchanged; axes aligned",
      "joint_names": list(spec.joint_names),
      "default_joint_pos": actual_default.tolist(),
      "action_scale": actual_scale.tolist(),
      "reset_height_m": calibrated_height(mode) + 0.003,
      "initial_checkpoint": "checkpoints/model_init.pt",
      "initial_checkpoint_sha256": hashlib.sha256(initial.read_bytes()).hexdigest(),
      "initialization": "actor, critic, both normalizers and exploration std inherited; fresh optimizer and iteration for changed V038 dynamics",
      "exploration_state": {
        k: v.detach().cpu().tolist()
        for k, v in state.items()
        if "std" in k and "normalizer" not in k
      },
      "source_recipe_changes": [
        "V038 asset/dynamics/collisions",
        "deployment default-pose offset",
        "geometry-calibrated height",
        "V038 motor telemetry and aligned symmetry",
      ],
    }
    (Path(log_dir) / "config/transfer_contract.json").write_text(
      json.dumps(contract, indent=2, ensure_ascii=False) + "\n"
    )
