"""Frozen V035 endpoint teachers for posture-conditioned distillation."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
from torch import nn


class FrozenActor(nn.Module):
  """Inference-only actor that exactly loads an RSL-RL MLP checkpoint."""

  mean: torch.Tensor
  std: torch.Tensor
  mlp: nn.Sequential

  def __init__(self, observation_dim: int, action_dim: int = 18):
    super().__init__()
    self.register_buffer("mean", torch.zeros(1, observation_dim))
    self.register_buffer("std", torch.ones(1, observation_dim))
    self.mlp = nn.Sequential(
      nn.Linear(observation_dim, 512),
      nn.ELU(),
      nn.Linear(512, 256),
      nn.ELU(),
      nn.Linear(256, 128),
      nn.ELU(),
      nn.Linear(128, action_dim),
    )

  @classmethod
  def from_checkpoint(cls, path: str | Path, observation_dim: int) -> "FrozenActor":
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    state = checkpoint.get("actor_state_dict")
    if state is None:
      raise KeyError(f"{path}: missing actor_state_dict")
    actor = cls(observation_dim)
    actor.mean.copy_(state["obs_normalizer._mean"])
    actor.std.copy_(state["obs_normalizer._std"])
    actor.mlp.load_state_dict(
      {
        key.removeprefix("mlp."): value
        for key, value in state.items()
        if key.startswith("mlp.")
      }
    )
    actor.eval()
    for parameter in actor.parameters():
      parameter.requires_grad_(False)
    return actor

  def forward(self, observation: torch.Tensor) -> torch.Tensor:
    return self.mlp((observation - self.mean) / (self.std + 1e-2))


class PostureTeacherEnsemble(nn.Module):
  """Blend endpoint actions while fading BC out through the transition interior."""

  def __init__(self, crawl: FrozenActor, biped: FrozenActor):
    super().__init__()
    self.crawl = crawl
    self.biped = biped

  def forward(
    self,
    crawl_observation: torch.Tensor,
    biped_observation: torch.Tensor,
    posture: torch.Tensor,
  ) -> tuple[torch.Tensor, torch.Tensor]:
    if posture.ndim != 1:
      raise ValueError("posture must have shape [batch]")
    posture = posture.clamp(0.0, 1.0)[:, None]
    actions = torch.lerp(
      self.crawl(crawl_observation), self.biped(biped_observation), posture
    )
    endpoint_weight = (2.0 * posture.sub(0.5).abs()).square()
    return actions, endpoint_weight


class DualPostureTeacherModel(nn.Module):
  """Endpoint teachers plus an E01 anchor for the transition interior.

  The environment's ``teacher`` group is a compact physical-state vector. This
  module reconstructs each teacher's original 68/66-dimensional observation,
  including separate recurrent previous-action fields, then converts both raw
  actions through their original scale and offset contracts before blending.
  """

  preloaded = True
  crawl_offset: torch.Tensor
  biped_offset: torch.Tensor
  crawl_scale: torch.Tensor
  biped_scale: torch.Tensor

  def __init__(
    self,
    obs: Any,
    obs_groups: dict[str, list[str]],
    obs_set: str,
    output_dim: int,
    crawl_checkpoint: str,
    biped_checkpoint: str,
    transition_checkpoint: str,
    endpoint_teacher_mix: float,
    crawl_offset: tuple[float, ...],
    biped_offset: tuple[float, ...],
    crawl_scale: tuple[float, ...],
    biped_scale: tuple[float, ...],
    **_: Any,
  ) -> None:
    super().__init__()
    if output_dim != 18:
      raise ValueError(f"V035 teachers require 18 actions, got {output_dim}")
    groups = obs_groups[obs_set]
    if tuple(groups) != ("teacher",):
      raise ValueError(f"teacher observation set must be ['teacher'], got {groups}")
    if obs["teacher"].shape[-1] != 76:
      raise ValueError("teacher physical-state observation must have 76 values")
    if obs["actor"].shape[-1] != 67:
      raise ValueError("transition anchor observation must have 67 values")
    if not 0.0 <= endpoint_teacher_mix <= 1.0:
      raise ValueError("endpoint_teacher_mix must be in [0, 1]")
    self.crawl = FrozenActor.from_checkpoint(crawl_checkpoint, 68)
    self.biped = FrozenActor.from_checkpoint(biped_checkpoint, 66)
    self.transition = FrozenActor.from_checkpoint(transition_checkpoint, 67)
    self.endpoint_teacher_mix = endpoint_teacher_mix
    self.register_buffer("crawl_offset", torch.tensor(crawl_offset)[None])
    self.register_buffer("biped_offset", torch.tensor(biped_offset)[None])
    self.register_buffer("crawl_scale", torch.tensor(crawl_scale)[None])
    self.register_buffer("biped_scale", torch.tensor(biped_scale)[None])

  def forward(self, obs: Any, **_: Any) -> tuple[torch.Tensor, torch.Tensor]:
    state = obs["teacher"]
    previous_absolute = state[:, 57:75]
    fresh = state[:, 75:76] > 0.5
    last_crawl = absolute_to_raw_previous(
      previous_absolute, self.crawl_offset, self.crawl_scale, fresh
    )
    last_biped = absolute_to_raw_previous(
      previous_absolute, self.biped_offset, self.biped_scale, fresh
    )
    crawl_obs = torch.cat(
      (
        state[:, 0:6],
        state[:, 12:15],
        state[:, 15:33] - self.crawl_offset,
        state[:, 33:51],
        last_crawl,
        state[:, 51:54],
        state[:, 55:57],
      ),
      dim=-1,
    )
    biped_obs = torch.cat(
      (
        state[:, 6:12],
        state[:, 12:15],
        state[:, 15:33] - self.biped_offset,
        state[:, 33:51],
        last_biped,
        state[:, 51:54],
      ),
      dim=-1,
    )
    crawl_raw = self.crawl(crawl_obs)
    biped_raw = self.biped(biped_obs)
    crawl_target = self.crawl_offset + crawl_raw * self.crawl_scale
    biped_target = self.biped_offset + biped_raw * self.biped_scale
    posture = state[:, 54:55].clamp(0.0, 1.0)
    endpoint_target = torch.lerp(crawl_target, biped_target, posture)
    transition_target = self.transition(obs["actor"])
    endpoint_focus = (2.0 * posture.sub(0.5).abs()).square()
    target = torch.lerp(
      transition_target,
      endpoint_target,
      self.endpoint_teacher_mix * endpoint_focus,
    )
    return target, torch.ones_like(posture)

  def reset(self, dones: torch.Tensor | None = None, **_: Any) -> None:
    del dones

  def update_normalization(self, obs: Any) -> None:
    del obs

  def get_hidden_state(self) -> None:
    return None

  def detach_hidden_state(self, dones: torch.Tensor | None = None) -> None:
    self.reset(dones)


def absolute_to_raw_previous(
  absolute: torch.Tensor,
  offset: torch.Tensor,
  scale: torch.Tensor,
  fresh: torch.Tensor,
) -> torch.Tensor:
  """Map the student's previous absolute target into one teacher's action space."""
  raw = (absolute - offset) / scale
  return torch.where(fresh, torch.zeros_like(raw), raw)
