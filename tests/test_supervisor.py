import json

import pytest

from pikachu_uniforce import supervisor


def test_failed_child_is_recorded_and_raises(tmp_path, monkeypatch):
  monkeypatch.setattr(supervisor, "OPS", tmp_path)
  monkeypatch.setattr(supervisor, "ROOT", tmp_path)
  s = supervisor.Supervisor({})

  class Failed:
    returncode = 17
    pid = 123

    def poll(self):
      return 17

  monkeypatch.setattr(supervisor.subprocess, "Popen", lambda *a, **k: Failed())
  with pytest.raises(RuntimeError, match="exited 17"):
    s.command("injected_failure", ["false"])
  state = json.loads((tmp_path / "status.json").read_text())
  assert state["stage"] == "injected_failure"
  assert (tmp_path / "injected_failure.log").exists()
  s.lock.close()


def test_completed_stage_is_not_repeated(tmp_path, monkeypatch):
  monkeypatch.setattr(supervisor, "OPS", tmp_path)
  monkeypatch.setattr(supervisor, "ROOT", tmp_path)
  s = supervisor.Supervisor({})
  s.state["completed"] = ["known"]
  monkeypatch.setattr(
    s, "command", lambda *a, **k: pytest.fail("completed stage repeated")
  )
  s.step("known", "train", [])
  s.lock.close()
