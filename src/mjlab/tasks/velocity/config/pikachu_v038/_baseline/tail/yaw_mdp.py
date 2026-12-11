"""pikachu_v038 本地训练组件：yaw_mdp。"""

import torch


def arm_yaw_excess_squared(env, asset_cfg, limit_rad: float) -> torch.Tensor:
  if limit_rad <= 0:
    raise ValueError("limit_rad must be positive")
  position = env.scene[asset_cfg.name].data.joint_pos[:, asset_cfg.joint_ids]
  return (position.abs() - limit_rad).clamp_min(0.0).square().sum(dim=-1)
