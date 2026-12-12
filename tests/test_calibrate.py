import json
import math
from types import SimpleNamespace

import pytest
import torch

from pikachu_uniforce import calibrate
from pikachu_uniforce.calibrate import Windows


def test_reset_blocks_history_windows_and_labels_end_of_interval():
  x = torch.arange(25.0).unsqueeze(-1)
  labels = x * 2
  valid = torch.ones(25, dtype=torch.bool)
  valid[2] = False
  data = [dict(x=x, y=labels, valid=valid)]
  windows = Windows(data, torch.zeros(1), torch.ones(1))
  assert windows.indices[0] == (0, 22)
  history, label = windows[0]
  assert history[0, 0] == 3
  assert history[-1, 0] == 22
  assert label[0] == 44


@pytest.mark.parametrize("estimator", [None, "student.pt"])
def test_collection_covers_failure_directions_in_both_control_sources(
  monkeypatch, estimator
):
  """Exercise the collector without simulation or training, including auto-reset."""
  num_envs = 8
  command = SimpleNamespace(force_h=torch.zeros(num_envs, 3), fixed_case=None)
  robot = SimpleNamespace(data=SimpleNamespace(heading_w=torch.zeros(num_envs)))

  class Env:
    device = "cpu"
    sim = SimpleNamespace(mj_model=SimpleNamespace(body_mass=torch.tensor([2.0])))
    scene = {"robot": robot}
    command_manager = SimpleNamespace(get_term=lambda name: command)

    def __init__(self):
      self.cases = []
      self.closed = False

    def reset(self, seed):
      self.cases.append(command.fixed_case)
      self.step_count = 0
      robot.data.heading_w.zero_()
      command.force_h[:] = torch.tensor([2.0, 0.0, 0.0])
      return {"actor": torch.zeros(num_envs, 1)}, {}

    def step(self, action):
      self.step_count += 1
      # End heading differs from the heading when force was applied. The command
      # has also moved to the next interval and must not become the label.
      robot.data.heading_w.fill_(math.pi / 2)
      command.force_h[:] = torch.tensor([99.0, 0.0, 0.0])
      done = torch.zeros(num_envs, dtype=torch.bool)
      timeout = torch.zeros_like(done)
      done[0] = self.step_count == 2
      timeout[1] = self.step_count == 3
      return {"actor": torch.zeros(num_envs, 1)}, None, done, timeout, {}

    def close(self):
      self.closed = True

  env = Env()
  calls = []

  def make_env(*args, **kwargs):
    calls.append(kwargs)
    return env

  monkeypatch.setattr(calibrate, "make_env", make_env)
  monkeypatch.setattr(
    calibrate,
    "make_runner",
    lambda *args, **kwargs: SimpleNamespace(
      get_inference_policy=lambda **kw: lambda obs: torch.zeros(num_envs, 1)
    ),
  )
  monkeypatch.setattr(calibrate, "proprioception", lambda env: torch.zeros(num_envs, 1))
  recipe = json.loads((calibrate.ROOT / "configs/adaptation.json").read_text())
  source = "estimated" if estimator else "oracle"
  count = recipe["closed_loop_rollouts" if estimator else "teacher_rollouts"]
  trajectories, weight = calibrate.collect(
    "crawl", "policy.pt", count, num_envs, estimator
  )
  assert calls == [dict(source=source, estimator_path=estimator or "")]
  assert env.closed
  # Assert the actual force schedule passed to the environment, independently of
  # the collector's scenario names. Include both signs and transient cases.
  required = [
    None,
    (0, 0, 0, "no_force"),
    (math.pi, 0.04, 0, "backward"),
    (-math.pi / 2, 0.04, 0, "right"),
    (0, 0.04, 0, "reverse"),
    (0, 0.04, 0, "pulse"),
    (0, 0.04, 0, "forward"),
    (math.pi / 2, 0.04, 0, "left"),
    (math.pi / 4, 0.04, 0, "diagonal"),
    (0, 0.04, 0, "rope"),
  ]
  assert all(case in env.cases for case in required)
  assert env.cases.count(None) >= 2
  assert env.cases.count((0, 0, 0, "no_force")) >= 2
  assert len(trajectories) == count * num_envs
  assert {tr["source"] for tr in trajectories} == {source}
  assert {tr["group"] for tr in trajectories} == set(range(8))
  expected = torch.tensor([0.0, -2.0, 0.0]) / weight
  assert torch.allclose(trajectories[0]["y"][0], expected, atol=1e-6)
  windows = Windows(trajectories[:2], torch.zeros(1), torch.ones(1))
  assert (0, 20) not in windows.indices  # Contains the termination at index 1.
  assert (0, 21) in windows.indices
  assert (1, 21) not in windows.indices  # Contains the timeout at index 2.
  assert (1, 22) in windows.indices
