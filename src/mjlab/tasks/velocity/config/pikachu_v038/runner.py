"""V0375 actor transfer for V038.

V038 的关节轴在 2026-11-26 重新导出后与 V0375 同向，局部扰动方向不需要符号
翻转；迁移只处理观测/动作维度与零位偏移。
"""

import hashlib
from pathlib import Path

import torch

from mjlab.asset_zoo.robots.pikachu.pikachu_v038_constants import (
  POLICY_ACTION_JOINT_NAMES,
)
from mjlab.tasks.velocity.rl import VelocityOnPolicyRunner


def observation_signs(
  terms: list[str], dims: list[tuple[int, ...]], joint_names: tuple[str, ...]
) -> torch.Tensor:
  """Build the old-to-new sign map for the flattened actor observation."""
  joint_signs = torch.ones(len(joint_names), dtype=torch.float32)
  pieces: list[torch.Tensor] = []
  for term, shape in zip(terms, dims, strict=True):
    size = int(torch.tensor(shape).prod())
    if term in ("joint_pos", "joint_vel", "actions"):
      if size != len(joint_names):
        raise ValueError(f"invalid V038 joint observation size for {term}: {size}")
      pieces.append(joint_signs)
    else:
      pieces.append(torch.ones(size))
  return torch.cat(pieces)


def migrate_v0375_actor(
  source: dict[str, torch.Tensor],
  terms: list[str],
  dims: list[tuple[int, ...]],
  joint_names: tuple[str, ...],
) -> dict[str, torch.Tensor]:
  """Map a V0375 actor into V038's local joint and action coordinates.

  The mapping is intentionally affine around each task's calibrated default
  pose. Default-pose offsets are handled by relative observations/actions;
  this function only maps local perturbation directions.
  """
  if joint_names != POLICY_ACTION_JOINT_NAMES:
    raise ValueError(f"V038 action order changed: {joint_names}")
  state = {key: value.clone() for key, value in source.items()}
  obs_sign = observation_signs(terms, dims, joint_names)
  action_sign = torch.ones(len(joint_names), dtype=torch.float32)

  first = state["mlp.0.weight"]
  if first.shape[1] != obs_sign.numel():
    raise ValueError(
      f"actor observation dimensions do not match checkpoint: "
      f"{obs_sign.numel()} != {first.shape[1]}"
    )
  obs_sign = obs_sign.to(device=first.device, dtype=first.dtype)
  for key in ("obs_normalizer._mean",):
    if key not in state or state[key].shape[-1] != obs_sign.numel():
      raise ValueError(f"checkpoint has an incompatible {key}")
    state[key] *= obs_sign
  state["mlp.0.weight"] *= obs_sign.unsqueeze(0)

  final_weight = state["mlp.6.weight"]
  final_bias = state["mlp.6.bias"]
  if final_weight.shape[0] != len(joint_names) or final_bias.shape != (
    len(joint_names),
  ):
    raise ValueError("checkpoint action dimensions are incompatible with V038")
  action_sign = action_sign.to(device=final_weight.device, dtype=final_weight.dtype)
  state["mlp.6.weight"] *= action_sign.unsqueeze(1)
  state["mlp.6.bias"] *= action_sign
  return state


class V038ActorTransferRunner(VelocityOnPolicyRunner):
  """Initialize only the V038 actor; critic and optimizer remain fresh."""

  def __init__(self, env, train_cfg, log_dir=None, device="cpu", **kwargs):
    source = Path(train_cfg.pop("source_checkpoint"))
    expected = train_cfg.pop("source_sha256")
    super().__init__(env, train_cfg, log_dir, device, **kwargs)
    if log_dir is None:
      return
    actual = hashlib.sha256(source.read_bytes()).hexdigest()
    if actual != expected:
      raise RuntimeError(f"V0375 checkpoint hash mismatch: {actual} != {expected}")

    raw = self.env.unwrapped
    action = raw.action_manager.get_term("joint_pos")
    joint_names = tuple(action.target_names)
    terms = list(raw.observation_manager.active_terms["actor"])
    dims = list(raw.observation_manager.group_obs_term_dim["actor"])
    checkpoint = torch.load(source, map_location=device, weights_only=False)
    migrated = migrate_v0375_actor(
      checkpoint["actor_state_dict"], terms, dims, joint_names
    )
    self.alg._raw_actor.load_state_dict(migrated, strict=True)
    print(f"[INFO] V038 actor initialized from {source} (sha256 {actual})")
