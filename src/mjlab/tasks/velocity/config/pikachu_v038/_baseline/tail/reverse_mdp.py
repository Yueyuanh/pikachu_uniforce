"""pikachu_v038 本地训练组件：reverse_mdp。"""

import math


def phase_joint_symmetry_l2(env, asset_cfg, position_scale=0.35, velocity_scale=4.0):
  if position_scale <= 0.0 or velocity_scale <= 0.0:
    raise ValueError("phase symmetry scales must be positive")
  robot = env.scene[asset_cfg.name]
  position = robot.data.joint_pos[:, asset_cfg.joint_ids]
  default = robot.data.default_joint_pos[:, asset_cfg.joint_ids]
  velocity = robot.data.joint_vel[:, asset_cfg.joint_ids]
  if position.shape[-1] % 2:
    raise ValueError("phase symmetry requires adjacent left/right joint pairs")
  position = ((position - default) / position_scale).reshape(position.shape[0], -1, 2)
  velocity = (velocity / velocity_scale).reshape(velocity.shape[0], -1, 2)
  error = (position[..., 0] - position[..., 1]).square()
  error += (velocity[..., 0] - velocity[..., 1]).square()
  command = env.command_manager.get_command("twist")
  assert command is not None
  moving = (command[:, :2].norm(dim=-1) + command[:, 2].abs()) > 0.04
  return error.mean(dim=-1) * moving


def arm_yaw_window_cost(env, asset_cfg, scale_rad: float = math.radians(10)):
  """Squared normalized distance outside left [+80,+90], right [-90,-80] degrees."""
  if scale_rad <= 0:
    raise ValueError("scale_rad must be positive")
  pos = env.scene[asset_cfg.name].data.joint_pos[:, asset_cfg.joint_ids]
  if pos.shape[-1] != 2:
    raise ValueError("arm yaw window requires left then right joints")
  low = pos.new_tensor([math.radians(80), math.radians(-90)])
  high = pos.new_tensor([math.radians(90), math.radians(-80)])
  excess = (low - pos).clamp_min(0) + (pos - high).clamp_min(0)
  return (excess / scale_rad).square().sum(dim=-1)


def reverse_leg_phase_symmetry_cost(env, asset_cfg):
  """Match half-cycle hind-leg motions for straight reverse commands."""
  command = env.command_manager.get_command("twist")
  assert command is not None
  reverse = (-command[:, 0] / 0.12).clamp(0.0, 1.0)
  straight = (command[:, 1].abs() < 0.04) & (command[:, 2].abs() < 0.05)
  return phase_joint_symmetry_l2(env, asset_cfg) * reverse * straight
