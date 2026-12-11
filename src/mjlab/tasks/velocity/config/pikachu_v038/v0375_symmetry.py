"""Sagittal symmetry for V038 aligned joint coordinates for the V0375 baseline recipe."""

from typing import cast

import torch
from tensordict import cat as td_cat

from mjlab.asset_zoo.robots.pikachu.pikachu_v038_constants import (
  POLICY_ACTION_JOINT_NAMES,
)

MIRROR_SIGN = {
  "hip_pitch": -1.0,
  "hip_roll": -1.0,
  "hip_yaw": -1.0,
  "knee": -1.0,
  "ankle": -1.0,
  "arm_pitch": -1.0,
  "arm_roll": -1.0,
  "arm_yaw": -1.0,
  "elbow": -1.0,
  "head_pitch": 1.0,
  "head_roll": -1.0,
  "head_yaw": -1.0,
  "tail_pitch": 1.0,
  "tail_yaw": -1.0,
}

_TERM_RULE = {
  "base_lin_vel": "polar",
  "base_ang_vel": "axial",
  "projected_gravity": "polar",
  "command": "command",
  "foot_height": "swap",
  "foot_air_time": "swap",
  "foot_contact": "swap",
  "foot_contact_forces": "foot_forces",
}


def _mirror_chunk(rule: str, chunk: torch.Tensor, dim: int) -> torch.Tensor:
  factors = {
    "polar": (1.0, -1.0, 1.0),
    "axial": (-1.0, 1.0, -1.0),
    "command": (1.0, -1.0, -1.0),
  }
  if rule in factors:
    if dim != 3:
      raise ValueError(f"expected a three-dimensional vector, got {dim}")
    return chunk * chunk.new_tensor(factors[rule])
  if rule == "swap":
    if dim % 2:
      raise ValueError(f"expected paired foot values, got {dim}")
    return torch.flip(chunk, dims=[-1])
  if rule == "foot_forces":
    if dim % 3 or (dim // 3) % 2:
      raise ValueError(f"expected paired 3D foot forces, got {dim}")
    vectors = chunk.reshape(*chunk.shape[:-1], dim // 3, 3)
    return (
      torch.flip(vectors, dims=[-2]) * chunk.new_tensor(factors["polar"])
    ).reshape(*chunk.shape[:-1], dim)
  raise ValueError(f"unknown mirror rule {rule}")


def _joint_type(name: str) -> str:
  if name.startswith(("head_", "tail_")):
    return name.removesuffix("_joint")
  return name.split("_", 1)[1].removesuffix("_joint")


def _partner(name: str) -> str:
  if name.startswith(("head_", "tail_")):
    return name
  prefix, rest = name.split("_", 1)
  return ("right_" if prefix == "left" else "left_") + rest


def _mirror_joints(value: torch.Tensor) -> torch.Tensor:
  names = POLICY_ACTION_JOINT_NAMES
  if value.shape[-1] != len(names):
    raise ValueError(
      f"V038 baseline joint/action dimension must be 23, got {value.shape[-1]}"
    )
  index = {name: i for i, name in enumerate(names)}
  permutation = torch.tensor(
    [index[_partner(name)] for name in names], device=value.device
  )
  signs = torch.tensor(
    [MIRROR_SIGN[_joint_type(name)] for name in names],
    device=value.device,
    dtype=value.dtype,
  )
  return value.index_select(-1, permutation) * signs


def _mirror_obs(value, terms, dims):
  pieces = []
  offset = 0
  for name, shape in zip(terms, dims, strict=True):
    size = int(torch.tensor(shape).prod())
    chunk = value[..., offset : offset + size]
    offset += size
    if name in ("joint_pos", "joint_vel", "actions"):
      pieces.append(_mirror_joints(chunk))
    else:
      rule = _TERM_RULE[name]
      pieces.append(_mirror_chunk(rule, chunk, size))
  if offset != value.shape[-1]:
    raise ValueError(
      f"V038 baseline observation layout mismatch: {offset} != {value.shape[-1]}"
    )
  return torch.cat(pieces, dim=-1)


def pikachu_v038_baseline_data_augmentation(env, obs=None, actions=None):
  """Append a sagittally mirrored batch, including tail pitch/yaw signs."""
  raw = env.unwrapped
  action_term = raw.action_manager.get_term("joint_pos")
  if tuple(action_term.target_names) != POLICY_ACTION_JOINT_NAMES:
    raise ValueError(
      f"V038 baseline action order changed: {tuple(action_term.target_names)}"
    )
  augmented_obs = None
  if obs is not None:
    mirrored = obs.clone()
    for group in ("actor", "critic"):
      mirrored[group] = _mirror_obs(
        cast(torch.Tensor, obs[group]),
        raw.observation_manager.active_terms[group],
        raw.observation_manager.group_obs_term_dim[group],
      )
    augmented_obs = td_cat((obs, mirrored), dim=0)
  augmented_actions = None
  if actions is not None:
    augmented_actions = torch.cat((actions, _mirror_joints(actions)), dim=0)
  return augmented_obs, augmented_actions
