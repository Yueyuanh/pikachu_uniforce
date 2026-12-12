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


def test_formatting_only_does_not_allow_another_training_round():
  name = "src/pikachu_uniforce/adaptation.py"
  assert not supervisor.semantic_change({name: "x=1\n"}, {name: "# comment\nx = 1\n"})
  assert supervisor.semantic_change({name: "x=1\n"}, {name: "x=2\n"})
  assert not supervisor.semantic_change({}, {"tests/test_adaptation.py": "x=2\n"})


def test_codex_blocked_result_does_not_trigger_training(tmp_path, monkeypatch):
  monkeypatch.setattr(supervisor, "OPS", tmp_path / "logs/operations")
  monkeypatch.setattr(supervisor, "ROOT", tmp_path)
  monkeypatch.setattr(supervisor, "git", lambda *args: "")
  app = supervisor.Supervisor({"codex": "codex", "codex_sandbox": "danger-full-access"})

  def response(*_args, **_kwargs):
    (supervisor.OPS / "review_result.json").write_text(
      json.dumps({"status": "blocked", "summary": "no shell access"})
    )

  monkeypatch.setattr(app, "command", response)
  with pytest.raises(RuntimeError, match="Codex blocked"):
    app.codex_review("review", {}, require_change=True)
  app.lock.close()
