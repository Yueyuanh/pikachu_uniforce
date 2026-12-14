import json

import numpy as np
import pytest

from pikachu_uniforce import play_records
from pikachu_uniforce.interaction import MouseTether


def test_drag_applies_only_grabbed_body_and_correct_point_torque():
  t = MouseTether()
  p = np.zeros((3, 3))
  R = np.tile(np.eye(3), (3, 1, 1))
  t.sync(p, R, np.array([10.0, 0, 0]))
  t.start(1, [10, 0, 0.1], [10.5, 0, 0.1], 7)
  F, T = t.wrench(p, R, p, np.zeros((3, 6)))
  assert np.allclose(F[1], [5, 0, 0])
  assert np.allclose(T[1], [0, 0.5, 0])
  assert not F[[0, 2]].any()
  t.clear(8)
  assert t.grab is not None
  t.clear(7)
  F, T = t.wrench(p, R, p, np.zeros((3, 6)))
  assert not F.any() and not T.any()


def test_wrong_client_cannot_replace_drag():
  t = MouseTether()
  p = np.zeros((2, 3))
  R = np.tile(np.eye(3), (2, 1, 1))
  t.sync(p, R, np.zeros(3))
  t.start(0, [0, 0, 0], [0.1, 0, 0], 1)
  t.start(1, [0, 0, 0], [0, 0.1, 0], 2)
  t.move([0, 0, 1], 2)
  assert t.grab.body_id == 0
  assert np.allclose(t.grab.target_scene, [0.1, 0, 0])


def test_checkpoint_selection_is_explicit_and_path_confined(tmp_path, monkeypatch):
  monkeypatch.setattr(play_records, "ROOT", tmp_path)
  run = tmp_path / "logs/run"
  (run / "metrics").mkdir(parents=True)
  (run / "checkpoints").mkdir()
  for n in ["model_1.pt", "model_999.pt"]:
    (run / "checkpoints" / n).touch()
  (run / "metrics/selection.json").write_text(
    json.dumps({"checkpoint": "logs/run/checkpoints/model_1.pt"})
  )
  assert play_records.resolve_checkpoint(run).name == "model_1.pt"
  outside = run / "secret.pt"
  outside.touch()
  with pytest.raises(ValueError):
    play_records.resolve_checkpoint(run, "../secret.pt")


def test_play_guide_is_idempotent_and_keeps_training_record(tmp_path, monkeypatch):
  monkeypatch.setattr(play_records, "ROOT", tmp_path)
  run = tmp_path / "logs/run"
  (run / "config").mkdir(parents=True)
  (run / "checkpoints").mkdir()
  (run / "checkpoints/model_1.pt").touch()
  (run / "config/run.json").write_text(
    json.dumps(dict(mode="crawl", last_checkpoint="checkpoints/model_1.pt"))
  )
  (run / "README.md").write_text("Original training record.\n")
  (run / "report/html").mkdir(parents=True)
  (run / "report/html/index.html").write_text("<h1>Evaluation</h1>")
  for _ in range(2):
    assert play_records.write_play_instructions(run)
  text = (run / "README.md").read_text()
  assert text.startswith("Original training record.")
  assert text.count(play_records.START) == 1
  assert "model_1.pt" in text and "m/s" in text
  assert (run / "report/html/index.html").read_text().count('href="play.html"') == 1


@pytest.mark.parametrize(
  "mode, expected_x, expected_y",
  [
    ("biped", (-0.6, 0.8), (-0.5, 0.5)),
    ("crawl", (-0.15, 0.5), (-0.08, 0.08)),
  ],
)
def test_pretrain_ranges_work_with_relocated_local_inputs(
  tmp_path, monkeypatch, mode, expected_x, expected_y
):
  source = play_records.ROOT / "inputs" / mode / "config/env.yaml"
  target = tmp_path / "inputs" / mode / "config/env.yaml"
  target.parent.mkdir(parents=True)
  target.write_text(source.read_text())
  monkeypatch.setattr(play_records, "ROOT", tmp_path)
  ranges = play_records.load_pretrain_velocity_ranges(mode)
  assert ranges["lin_vel_x"] == expected_x
  assert ranges["lin_vel_y"] == expected_y
