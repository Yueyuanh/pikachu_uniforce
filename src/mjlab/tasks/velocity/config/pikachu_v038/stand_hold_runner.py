"""Protected E07 actor initialized directly from the pinned V0375 pre-train."""

import copy
import hashlib
import json
from pathlib import Path

import torch
from rsl_rl.models import MLPModel
from rsl_rl.modules import EmpiricalNormalization
from rsl_rl.utils import unpad_trajectories
from tensordict import cat as td_cat

from mjlab.asset_zoo.robots.pikachu.pikachu_v038_constants import (
  BIPED_INIT_STATE,
  BIPED_JOINT_POS,
  BIPED_STAND_HEIGHT,
  POLICY_ACTION_JOINT_NAMES,
)
from mjlab.tasks.velocity.rl import VelocityOnPolicyRunner

from .v0375_symmetry import _mirror_joints, _mirror_obs


def pose_contract():
  """Persist the physical meaning of relative observations and raw actions."""
  return {
    "version": 2,
    "source": "pikachu_v038_constants.BIPED_INIT_STATE",
    "height_target_m": BIPED_STAND_HEIGHT,
    "reset_position_m": list(BIPED_INIT_STATE.pos),
    "joint_names": list(POLICY_ACTION_JOINT_NAMES),
    "default_joint_pos": [
      BIPED_JOINT_POS.get(n, 0.0) for n in POLICY_ACTION_JOINT_NAMES
    ],
  }


def validate_pose_contract(checkpoint):
  if (checkpoint.get("infos") or {}).get("v038_stand_hold_pose") != pose_contract():
    raise ValueError(
      "V038 stand-hold checkpoint pose mismatch: this task uses the constants "
      "BIPED_INIT_STATE and BIPED_STAND_HEIGHT. Legacy E05 checkpoints use "
      "different actor or observation contracts and cannot be played or resumed "
      "here. Replay them with their recorded training commit; train an E07 run."
    )


class SplitNormalizer(torch.nn.Module):
  def __init__(self):
    super().__init__()
    self.legacy = EmpiricalNormalization(81)

  def forward(self, x):
    return torch.cat((self.legacy(x[..., :81]), x[..., 81:]), -1)

  def update(self, x):
    del x  # Keep the pre-train coordinate system fixed during E07.


class HoldActor(MLPModel):
  """Frozen pre-train actor plus bounded trainable stand/motion residuals.

  The base actor, its normalizer and exploration standard deviation are immutable.
  PPO can only change the residual: at most 1.0 raw action while standing and
  0.25 while moving. This prevents the unconstrained policy overwrite seen in E06.
  """

  def __init__(self, *args, **kwargs):
    super().__init__(*args, **kwargs)
    if self.obs_dim != 87 or not self.obs_normalization:
      raise ValueError("E07 requires 81 legacy channels plus six fixed-scale channels")
    self.obs_normalizer = SplitNormalizer()
    self.residual_mlp = copy.deepcopy(self.mlp)
    self.residual_mlp[-1].weight.data.zero_()
    self.residual_mlp[-1].bias.data.zero_()
    for parameter in self.mlp.parameters():
      parameter.requires_grad_(False)
    if self.distribution is not None:
      for parameter in self.distribution.parameters():
        parameter.requires_grad_(False)

  def forward(self, obs, masks=None, hidden_state=None, stochastic_output=False):
    obs = unpad_trajectories(obs, masks) if masks is not None else obs
    raw = torch.cat([obs[group] for group in self.obs_groups], dim=-1)
    latent = self.get_latent(obs, masks, hidden_state)
    base = self.mlp(latent)
    residual = torch.tanh(self.residual_mlp(latent))
    command = raw[..., -9:-6]
    standing = (command[..., :2].norm(dim=-1) < 0.01) & (
      command[..., 2].abs() < 0.02
    )
    limit = torch.where(standing, 1.0, 0.25).unsqueeze(-1)
    output = base + limit * residual
    if self.distribution is not None:
      if stochastic_output:
        self.distribution.update(output)
        return self.distribution.sample()
      return self.distribution.deterministic_output(output)
    return output


def migrate_actor(source):
  if source["mlp.0.weight"].shape[1] != 81:
    raise ValueError("expected an 81-dimensional parent actor")
  result = {
    k.replace("obs_normalizer.", "obs_normalizer.legacy."): v.clone()
    for k, v in source.items()
  }
  old = result["mlp.0.weight"]
  result["mlp.0.weight"] = torch.cat((old, old.new_zeros(old.shape[0], 6)), -1)
  for key, value in tuple(result.items()):
    if key.startswith("mlp."):
      result["residual_" + key] = value.clone()
  result["residual_mlp.6.weight"].zero_()
  result["residual_mlp.6.bias"].zero_()
  return result


def hold_augmentation(env, obs=None, actions=None):
  raw = env.unwrapped
  if (
    tuple(raw.action_manager.get_term("joint_pos").target_names)
    != POLICY_ACTION_JOINT_NAMES
  ):
    raise ValueError("E07 action order changed")
  augmented = None
  if obs is not None:
    mirrored = obs.clone()
    for group in ("actor", "critic"):
      terms = list(raw.observation_manager.active_terms[group])
      dims = list(raw.observation_manager.group_obs_term_dim[group])
      if terms[-1] != "stand_hold" or dims[-1] != (6,):
        raise ValueError("anchor observation must be the final six channels")
      legacy = _mirror_obs(obs[group][..., :-6], terms[:-1], dims[:-1])
      anchor = obs[group][..., -6:] * obs[group].new_tensor((1, -1, 1, -1, 1, 1))
      mirrored[group] = torch.cat((legacy, anchor), -1)
    augmented = td_cat((obs, mirrored), dim=0)
  mirrored_actions = (
    None if actions is None else torch.cat((actions, _mirror_joints(actions)), 0)
  )
  return augmented, mirrored_actions


class HoldRunner(VelocityOnPolicyRunner):
  def save(self, path: str, infos=None):
    if hasattr(self, "_protected_state"):
      current = self.alg._raw_actor.state_dict()
      changed = [
        key
        for key, value in self._protected_state.items()
        if not torch.equal(current[key].detach().cpu(), value)
      ]
      if changed:
        raise RuntimeError(f"E07 protected pre-train state changed: {changed}")
    super().save(path, {**(infos or {}), "v038_stand_hold_pose": pose_contract()})

  def load(self, path, load_cfg=None, strict=True, map_location=None):
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    validate_pose_contract(checkpoint)
    return super().load(path, load_cfg, strict, map_location)

  def __init__(self, env, train_cfg, log_dir=None, device="cpu", **kwargs):
    source = Path(train_cfg.pop("source_checkpoint"))
    expected = train_cfg.pop("source_sha256")
    super().__init__(env, train_cfg, log_dir, device, **kwargs)
    if env.unwrapped.cfg.scene.entities["robot"].init_state != BIPED_INIT_STATE:
      raise ValueError("V038 stand-hold must use constants BIPED_INIT_STATE")
    if log_dir is None:
      return
    actual = hashlib.sha256(source.read_bytes()).hexdigest()
    if actual != expected:
      raise ValueError(f"E07 parent SHA mismatch: {actual}")
    raw = env.unwrapped
    if (
      tuple(raw.action_manager.get_term("joint_pos").target_names)
      != POLICY_ACTION_JOINT_NAMES
    ):
      raise ValueError("E07 action order changed")
    terms = raw.observation_manager.active_terms["actor"]
    if terms != [
      "base_lin_vel",
      "base_ang_vel",
      "projected_gravity",
      "joint_pos",
      "joint_vel",
      "actions",
      "command",
      "stand_hold",
    ]:
      raise ValueError(f"E07 legacy observation order changed: {terms}")
    parent = torch.load(source, map_location=device, weights_only=False)
    self.alg._raw_actor.load_state_dict(
      migrate_actor(parent["actor_state_dict"]), strict=True
    )
    self._protected_state = {
      key: value.detach().cpu().clone()
      for key, value in self.alg._raw_actor.state_dict().items()
      if key.startswith(("mlp.", "obs_normalizer.", "distribution."))
    }
    initial = Path(log_dir) / "checkpoints/model_init.pt"
    self.save(str(initial), {"role": "pinned original pre-train before any E07 update"})
    contract = {
      "parent_sha256": actual,
      "initialization": "pinned original V0375 pre-train actor, normalizer and exploration std; fresh bounded residual actor, critic, critic normalizer, optimizer and iteration",
      "observation_dimensions": {"actor": 87, "critic": 99, "legacy_actor": 81},
      "anchor_normalization": "fixed analytical scales; no empirical statistics",
      "new_first_layer_columns": "six exact zeros in base and residual; residual output layer starts at exact zero",
      "protection": "base actor, legacy normalizer and exploration std frozen and tensor-checked at every checkpoint; trainable residual tanh limits are 1.0 standing and 0.25 moving",
      "initial_checkpoint_sha256": hashlib.sha256(initial.read_bytes()).hexdigest(),
      "action_contract": "23 joints, scales and V038 PD/motor limits retained; observation/action defaults now use V038 constants, not legacy deployment offsets",
      "pose_contract": pose_contract(),
      "compatibility": "parent weights are a warm start only; changed physical defaults do not preserve the parent's closed-loop behavior; old E05 resume/play rejected",
    }
    (Path(log_dir) / "config/transfer_contract.json").write_text(
      json.dumps(contract, indent=2) + "\n"
    )
