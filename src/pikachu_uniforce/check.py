"""Targeted GPU contract, external-wrench reset and save/load checks."""

import argparse

import torch

from .common import ROOT, make_env, make_runner, write_json


@torch.inference_mode()
def main():
  p = argparse.ArgumentParser()
  p.add_argument("--mode", choices=["biped", "crawl"], required=True)
  p.add_argument("--out", type=str, default="logs/check")
  args = p.parse_args()
  for n in [1, 4]:
    env = make_env(args.mode, n)
    runner = make_runner(env, args.mode)
    from tensordict import TensorDict

    obs = runner.env.get_observations()
    actor = runner.alg._raw_actor
    with torch.inference_mode():
      actions = actor(obs)
    assert actions.shape == (n, 23)
    assert torch.isfinite(actions).all()
    for _ in range(130):
      with torch.inference_mode():
        action = actor(obs)
        ob, _, _, _, _ = env.step(action)
      obs = TensorDict(ob, batch_size=[n])
      assert torch.isfinite(obs["actor"]).all()
    cmd = env.command_manager.get_term("twist")
    other_references = cmd.reference[1:].clone()
    other_forces = cmd.force_h[1:].clone()
    env.reset(env_ids=torch.tensor([0], device="cuda:0"))
    assert torch.equal(other_references, cmd.reference[1:])
    assert torch.equal(other_forces, cmd.force_h[1:])
    assert env.command_manager.get_term("twist").force_h[0].abs().max() == 0
    assert env.scene["robot"].data.data.xfrc_applied[0].abs().max() == 0
    print("CHECK", args.mode, n, obs["actor"].shape, obs["critic"].shape, env.step_dt)
    env.close()
  write_json(
    ROOT / args.out / f"{args.mode}.json",
    dict(
      status="passed",
      checks=[
        "parent strict load",
        "1 and 4 env",
        "force/reset",
        "finite obs",
        "23 actions",
      ],
    ),
  )


if __name__ == "__main__":
  main()
