"""Rollout-disjoint calibration on teacher and actual estimated-force control."""

import argparse
import json
import math
from collections import Counter
from pathlib import Path

import torch
from tensordict import TensorDict
from torch.utils.data import DataLoader, Dataset

from .common import ROOT, make_env, make_runner, write_json
from .estimator import ResidualTCN, proprioception
from .tasks import heading_rotate

# Repeat the same coverage in teacher and estimated control. Fixed directions are
# world-frame forces; the label still uses the heading at the interval end.
COLLECTION_CASES = (
  ("random", None),
  ("no_force", (0, 0, 0, "no_force")),
  ("backward", (math.pi, 0.04, 0, "backward")),
  ("right", (-math.pi / 2, 0.04, 0, "right")),
  ("reverse", (0, 0.04, 0, "reverse")),
  ("pulse", (0, 0.04, 0, "pulse")),
  ("forward", (0, 0.04, 0, "forward")),
  ("left", (math.pi / 2, 0.04, 0, "left")),
  ("diagonal", (math.pi / 4, 0.04, 0, "diagonal")),
  ("rope", (0, 0.04, 0, "rope")),
  ("random", None),
  ("no_force", (0, 0, 0, "no_force")),
)


@torch.inference_mode()
def collect(mode, checkpoint, count, num_envs, estimator=None):
  env = make_env(
    mode,
    num_envs,
    source="estimated" if estimator else "oracle",
    estimator_path=str(estimator or ""),
  )
  runner = make_runner(env, mode, checkpoint=checkpoint)
  policy = runner.get_inference_policy(device=env.device)
  weight = float(env.sim.mj_model.body_mass.sum()) * 9.81
  trajectories = []
  try:
    for rollout in range(count):
      cmd = env.command_manager.get_term("twist")
      scenario, cmd.fixed_case = COLLECTION_CASES[rollout % len(COLLECTION_CASES)]
      obs, _ = env.reset(seed=1000 + rollout + (100 if estimator else 0))
      obs = TensorDict(obs, batch_size=[num_envs])
      xs, ys, valid = [], [], []
      for _step in range(500):
        applied_world = heading_rotate(
          cmd.force_h, env.scene["robot"].data.heading_w
        ).clone()
        ob, _, done, timeout, _ = env.step(policy(obs))
        obs = TensorDict(ob, batch_size=[num_envs])
        label = (
          heading_rotate(applied_world, env.scene["robot"].data.heading_w, True)
          / weight
        )
        xs.append(proprioception(env).cpu())
        ys.append(label.cpu())
        valid.append((~(done | timeout)).cpu())
      x, y, mask = torch.stack(xs, 1), torch.stack(ys, 1), torch.stack(valid, 1)
      for i in range(num_envs):
        trajectories.append(
          dict(
            x=x[i],
            y=y[i],
            valid=mask[i],
            group=i % 8,
            scenario=scenario,
            source="estimated" if estimator else "oracle",
            rollout=rollout,
          )
        )
      print(
        "COLLECT",
        mode,
        "estimated" if estimator else "oracle",
        rollout + 1,
        count,
        flush=True,
      )
  finally:
    env.close()
  return trajectories, weight


class Windows(Dataset):
  def __init__(self, trajectories, mean, std):
    self.data, self.mean, self.std = trajectories, mean, std
    self.indices = [
      (i, t)
      for i, tr in enumerate(trajectories)
      for t in range(19, len(tr["x"]))
      if tr["valid"][t - 19 : t + 1].all()
    ]
    if not self.indices:
      raise ValueError("no reset-free 20-frame history windows")

  def __len__(self):
    return len(self.indices)

  def __getitem__(self, index):
    i, t = self.indices[index]
    tr = self.data[i]
    return (tr["x"][t - 19 : t + 1] - self.mean) / self.std, tr["y"][t]


def fit(trajectories, path, epochs, weight):
  groups = [
    [tr for tr in trajectories if predicate(tr["group"])]
    for predicate in (lambda g: g < 6, lambda g: g == 6, lambda g: g == 7)
  ]
  joined = torch.cat([tr["x"] for tr in groups[0]])
  mean, std = joined.mean(0), joined.std(0).clamp_min(0.02)
  datasets = [Windows(group, mean, std) for group in groups]
  torch.manual_seed(42)
  model = ResidualTCN(len(mean)).cuda()
  optimizer = torch.optim.Adam(model.parameters(), lr=0.0005)
  best, patience, history = float("inf"), 0, []
  for epoch in range(epochs):
    model.train()
    for x, y in DataLoader(datasets[0], batch_size=512, shuffle=True):
      error = model(x.cuda()) - y.cuda()
      loss = error.square().mean()
      optimizer.zero_grad()
      loss.backward()
      torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
      optimizer.step()
    model.eval()
    with torch.no_grad():
      errors = [
        (model(x.cuda()).cpu() - y).square()
        for x, y in DataLoader(datasets[1], batch_size=512)
      ]
      score = torch.cat(errors).mean().sqrt().item()
    history.append(dict(epoch=epoch, validation_nrmse=score))
    if score < best:
      best, patience = score, 0
      torch.save(
        dict(
          kind="proprio-tcn-v2",
          features=len(mean),
          state=model.state_dict(),
          mean=mean,
          std=std,
          history_frames=20,
          label="applied world force during preceding control interval, rotated to end heading / weight",
          weight_N=weight,
        ),
        path,
      )
    else:
      patience += 1
    if epoch % 5 == 0:
      print("FIT", epoch, score, flush=True)
    if patience >= 8:
      break
  model.load_state_dict(torch.load(path, weights_only=False)["state"])
  errors, zero_errors = [], []
  with torch.no_grad():
    for x, y in DataLoader(datasets[2], batch_size=512):
      error = (model(x.cuda()).cpu() - y).square()
      errors.append(error)
      zero_errors.append(error[y.norm(dim=-1) < 1e-6])
  score = torch.cat(errors).mean().sqrt().item()
  zero = torch.cat(zero_errors).mean().sqrt().item()
  return dict(
    kind="proprio-tcn-v2",
    test_nrmse=score,
    test_rmse_N=score * weight,
    zero_rmse_N=zero * weight,
    validation_best=best,
    history=history,
    windows=[len(d) for d in datasets],
    trajectories=[len(g) for g in groups],
    passed=score <= 0.02,
    limitation="sensorless proprioceptive student; CPU GMO/QP remains separate reference; closed-loop gate required",
  )


def main():
  p = argparse.ArgumentParser()
  p.add_argument("--mode", choices=["biped", "crawl"], required=True)
  p.add_argument("--checkpoint", type=Path, required=True)
  p.add_argument("--run-dir", type=Path, required=True)
  p.add_argument("--phase", choices=["before", "after"], default="before")
  p.add_argument("--initial-estimator", type=Path)
  args = p.parse_args()
  torch.set_num_threads(4)
  recipe = json.loads((ROOT / "configs/adaptation.json").read_text())
  out = args.run_dir.resolve()
  if not out.is_relative_to(ROOT / "logs"):
    raise ValueError("calibration outputs must stay in project logs")
  for sub in ("metrics", "checkpoints", "config"):
    (out / sub).mkdir(parents=True, exist_ok=True)
  path = out / "checkpoints/force_estimator.pt"
  teacher, weight = collect(
    args.mode, args.checkpoint, recipe["teacher_rollouts"], recipe["collection_envs"]
  )
  if args.initial_estimator is None:
    fit(teacher, path, recipe["estimator_epochs"], weight)
  closed, _ = collect(
    args.mode,
    args.checkpoint,
    recipe["closed_loop_rollouts"],
    recipe["collection_envs"],
    args.initial_estimator or path,
  )
  data = teacher + closed
  torch.save(data, out / f"metrics/calibration_{args.phase}.pt")
  result = fit(data, path, recipe["estimator_epochs"], weight)
  result.update(
    policy=str(args.checkpoint),
    phase=args.phase,
    teacher_trajectories=len(teacher),
    closed_loop_trajectories=len(closed),
    source_scenarios={
      source: dict(Counter(tr["scenario"] for tr in data if tr["source"] == source))
      for source in ("oracle", "estimated")
    },
    sample_hz=50,
    feature_frame="body proprioception; labels end-of-interval heading",
    split="entire environment trajectories: group 0-5 train, 6 validation, 7 test",
    recipe=recipe,
  )
  write_json(out / f"metrics/estimator_{args.phase}.json", result)
  write_json(out / "metrics/estimator_summary.json", result)
  print(
    "CALIBRATION",
    json.dumps({k: v for k, v in result.items() if k != "history"}),
    flush=True,
  )


if __name__ == "__main__":
  main()
