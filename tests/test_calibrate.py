import json
import math
import sys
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


def test_training_emphasizes_zero_force_while_moving_without_changing_labels():
  target = torch.tensor([[0.0, 0, 0], [0.0, 0, 0], [0.04, 0, 0]])
  prediction = (target + 0.01).requires_grad_()
  velocity = torch.tensor([[0.0, 0, 0], [0.05, 0, 0], [0.05, 0, 0]])
  loss = calibrate.force_training_loss(prediction, target, velocity, 4.0)
  loss.backward()
  # Five times the gradient on the moving, released robot; stationary zero
  # force and actual nonzero force retain their original supervision strength.
  assert torch.allclose(prediction.grad[1], prediction.grad[0] * 5)
  assert torch.allclose(prediction.grad[2], prediction.grad[0])
  assert torch.allclose(loss, torch.tensor(0.0001 * 7 / 3))
  rotated = velocity[:, [1, 0, 2]]
  assert torch.allclose(
    loss, calibrate.force_training_loss(prediction, target, rotated, 4.0)
  )
  assert torch.allclose(
    calibrate.force_training_loss(prediction, target, velocity, 0),
    (prediction - target).square().mean(),
  )


@pytest.mark.parametrize("use_initial", [False, True])
def test_calibration_recollects_under_updated_student_and_keeps_prior_rounds(
  monkeypatch, tmp_path, use_initial
):
  recipe = json.loads((calibrate.ROOT / "configs/adaptation.json").read_text())
  assert recipe["closed_loop_rounds"] == 2
  assert recipe["zero_force_motion_weight"] == 4.0
  (tmp_path / "configs").mkdir()
  (tmp_path / "configs/adaptation.json").write_text(json.dumps(recipe))
  run = tmp_path / "logs/run"
  initial = tmp_path / "initial.pt"
  initial.write_text("initial")
  argv = [
    "calibrate",
    "--mode",
    "biped",
    "--checkpoint",
    "policy.pt",
    "--run-dir",
    str(run),
  ]
  if use_initial:
    argv.extend(["--initial-estimator", str(initial)])
  monkeypatch.setattr(sys, "argv", argv)
  monkeypatch.setattr(calibrate, "ROOT", tmp_path)
  controlled_by, fits = [], []

  def collect(mode, checkpoint, count, num_envs, estimator=None):
    generation = estimator.read_text() if estimator else "teacher"
    controlled_by.append(generation)
    return [
      dict(
        source="estimated" if estimator else "oracle",
        scenario="reverse",
        group=g,
        generation=generation,
      )
      for g in range(8)
    ], 120.0

  def fit(data, path, epochs, weight, motion_weight):
    fits.append([tr.copy() for tr in data])
    assert motion_weight == 4.0
    assert weight == 120.0
    path.write_text(f"student_{len(fits)}")
    return dict(test_nrmse=0.01, zero_rmse_N=0.1)

  monkeypatch.setattr(calibrate, "collect", collect)
  monkeypatch.setattr(calibrate, "fit", fit)
  calibrate.main()
  if use_initial:
    assert controlled_by == ["teacher", "initial", "student_1"]
    assert [len(data) for data in fits] == [16, 24]
  else:
    assert controlled_by == ["teacher", "student_1", "student_2"]
    assert [len(data) for data in fits] == [8, 16, 24]
  assert [tr.get("closed_loop_round", 0) for tr in fits[-1]] == (
    [0] * 8 + [1] * 8 + [2] * 8
  )
  for round_id in (0, 1, 2):
    assert {
      tr["group"] for tr in fits[-1] if tr.get("closed_loop_round", 0) == round_id
    } == set(range(8))
  result = json.loads((run / "metrics/estimator_summary.json").read_text())
  assert result["teacher_trajectories"] == 8
  assert result["closed_loop_trajectories"] == 16
  assert [r["total_trajectories"] for r in result["closed_loop_rounds"]] == [16, 24]
