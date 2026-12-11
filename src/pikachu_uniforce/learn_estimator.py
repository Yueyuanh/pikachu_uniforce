import argparse
from pathlib import Path

import torch
from torch.utils.data import DataLoader, TensorDataset

from .common import make_env, make_runner, write_json
from .estimator import MomentumProjection, ResidualTCN, proprioception


@torch.inference_mode()
def collect(mode, checkpoint, out):
  from tensordict import TensorDict

  env = make_env(mode, num_envs=4)
  physics = MomentumProjection(env)
  runner = make_runner(env, mode, checkpoint=checkpoint)
  policy = runner.get_inference_policy(device="cuda:0")
  trajectories = []
  for rollout in range(8):
    obs, _ = env.reset(seed=100 + rollout)
    physics.reset(torch.arange(4, device=env.device))
    obs = TensorDict(obs, batch_size=[4])
    xs = []
    ys = []
    valid = []
    for _step in range(350):
      label = env.command_manager.get_term("twist").force_h.clone() / physics.weight
      with torch.inference_mode():
        ob, _, ended, timeout, _ = env.step(policy(obs))
      obs = TensorDict(ob, batch_size=[4])
      done = ended | timeout
      physical = physics.update(env)
      xs.append(torch.cat((proprioception(env), physical), -1).cpu())
      ys.append((label - physical[:, :3]).cpu())
      valid.append((~done).cpu())
      physics.reset(done.nonzero().flatten())
    x = torch.stack(xs, 1)
    y = torch.stack(ys, 1)
    mask = torch.stack(valid, 1)
    for i in range(4):
      trajectories.append((x[i], y[i], mask[i]))
    write_json(
      out / "config/collection_progress.json", dict(rollout=rollout + 1, total=8)
    )
  env.close()
  torch.save(trajectories, out / "metrics/force_dataset.pt")
  return trajectories


def windows(trajectories, mean, std):
  X = []
  Y = []
  for x, y, valid in trajectories:
    for t in range(19, len(x)):
      if valid[t - 19 : t + 1].all():
        X.append((x[t - 19 : t + 1] - mean) / std)
        Y.append(y[t])
  if not X:
    raise RuntimeError("no reset-free history windows collected")
  return TensorDataset(torch.stack(X), torch.stack(Y))


def main():
  p = argparse.ArgumentParser()
  p.add_argument("--mode", choices=["biped", "crawl"], required=True)
  p.add_argument("--checkpoint", type=Path, required=True)
  p.add_argument("--run-dir", type=Path, required=True)
  args = p.parse_args()
  out = args.run_dir
  for sub in ["metrics", "config", "checkpoints"]:
    (out / sub).mkdir(parents=True, exist_ok=True)
  trajectories = collect(args.mode, args.checkpoint, out)
  # Whole trajectories are disjoint before constructing any history windows.
  train, validation, test = trajectories[:24], trajectories[24:28], trajectories[28:]
  joined = torch.cat([x for x, _, _ in train])
  mean = joined.mean(0)
  std = joined.std(0).clamp_min(0.02)
  sets = [windows(group, mean, std) for group in [train, validation, test]]
  torch.manual_seed(42)
  model = ResidualTCN(len(mean)).cuda()
  optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
  best = float("inf")
  patience = 0
  history = []
  for epoch in range(80):
    model.train()
    for x, y in DataLoader(sets[0], batch_size=256, shuffle=True):
      pred = model(x.cuda())
      loss = torch.nn.functional.smooth_l1_loss(pred, y.cuda(), beta=0.02)
      optimizer.zero_grad()
      loss.backward()
      optimizer.step()
    model.eval()
    with torch.no_grad():
      x, y = sets[1].tensors
      error = float(((model(x.cuda()).cpu() - y) ** 2).mean().sqrt())
    history.append(dict(epoch=epoch, validation_nrmse=error))
    if error < best:
      best = error
      patience = 0
      torch.save(
        dict(features=len(mean), state=model.state_dict(), mean=mean, std=std),
        out / "checkpoints/force_estimator.pt",
      )
    else:
      patience += 1
    if patience >= 10:
      break
  ckpt = torch.load(out / "checkpoints/force_estimator.pt", weights_only=False)
  model.load_state_dict(ckpt["state"])
  with torch.no_grad():
    x, y = sets[2].tensors
    error = float(((model(x.cuda()).cpu() - y) ** 2).mean().sqrt())
  write_json(
    out / "metrics/estimator_summary.json",
    dict(
      test_nrmse=error,
      validation_best=best,
      history=history,
      trajectories={"train": 24, "validation": 4, "test": 4},
      limitation="single known torso attachment; nominal CPU dynamics; geometric support estimate; pilot dataset",
      passed=error <= 0.02,
    ),
  )
  print("Estimator held-out NRMSE", error)


if __name__ == "__main__":
  main()
