"""GPU check of true reward commands, estimated actor inputs and scoped resets."""

import argparse
import json

import torch
from tensordict import TensorDict

from pikachu_uniforce.adaptation import (
  actor_command,
  actor_hold_observation,
  actor_phase_observation,
  true_velocity_tracking,
)
from pikachu_uniforce.common import ROOT, make_env, make_runner, write_json
from pikachu_uniforce.estimator import ResidualTCN, proprioception


@torch.inference_mode()
def check(mode):
  recipe = json.loads((ROOT / "configs/adaptation.json").read_text())
  out = ROOT / "logs/check_closed_loop"
  out.mkdir(parents=True, exist_ok=True)
  parent = make_env(mode, 4)
  features = proprioception(parent).shape[-1]
  parent.close()
  model = ResidualTCN(features)
  for parameter in model.parameters():
    parameter.zero_()
  model.head.bias[0] = 0.015
  path = out / f"probe_{mode}.pt"
  torch.save(
    dict(
      kind="proprio-tcn-v2",
      features=features,
      state=model.state_dict(),
      mean=torch.zeros(features),
      std=torch.ones(features),
    ),
    path,
  )
  env = make_env(
    mode, 4, adaptation=dict(student_path=path, total_steps=1, recipe=recipe)
  )
  try:
    runner = make_runner(env, mode)
    obs = runner.env.get_observations()
    policy = runner.get_inference_policy(device=env.device)
    for _ in range(35):
      data, _, _, _, _ = env.step(policy(obs))
      obs = TensorDict(data, batch_size=[4])
    cmd = env.command_manager.get_term("twist")
    assert cmd.alpha == 1
    assert not cmd.command.any()
    assert actor_command(env)[:, 0].min() > 0.02
    if mode == "crawl":
      assert actor_phase_observation(env).norm(dim=-1).min() > 0.5
    else:
      assert not actor_hold_observation(env)[:, -1].any()
    before = true_velocity_tracking(env).clone()
    cmd.actor_reference *= -1
    assert torch.equal(before, true_velocity_tracking(env))
    previous = cmd.student.history[1:].clone()
    env.reset(env_ids=torch.tensor([0], device=env.device))
    assert torch.equal(previous, cmd.student.history[1:])
    assert cmd.student.count[0] <= 1
    assert torch.isfinite(obs["actor"]).all()
    write_json(
      out / f"{mode}.json",
      dict(
        passed=True,
        alpha=cmd.alpha,
        actor=list(obs["actor"].shape),
        critic=list(obs["critic"].shape),
      ),
    )
    print("PASS closed-loop contract", mode)
  finally:
    env.close()


if __name__ == "__main__":
  p = argparse.ArgumentParser()
  p.add_argument("--mode", choices=["biped", "crawl"], required=True)
  check(p.parse_args().mode)
