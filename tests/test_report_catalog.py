from pathlib import Path

import pytest

from pikachu_uniforce.report_catalog import (
  consolidate_pages,
  missing_links,
  write_page,
)


def test_migration_preserves_media_and_cross_page_links(tmp_path):
  run = tmp_path / "run"
  (run / "metrics").mkdir(parents=True)
  (run / "metrics/trace.csv").write_text("time,force\n")
  (run / "evaluation/video").mkdir(parents=True)
  (run / "evaluation/video/force.mp4").touch()
  (run / "index.html").write_text('<a href="estimated.html#forward">评估</a>')
  (run / "estimated.html").write_text(
    '<video src="evaluation/video/force.mp4"></video>'
    '<a href="metrics/trace.csv">数据</a><a href="https://example.org/">外链</a>'
  )
  assert len(consolidate_pages(run)) == 2
  assert not list(run.glob("*.html"))
  assert 'href="estimated.html#forward"' in (run / "report/html/index.html").read_text()
  assert (
    'src="../../evaluation/video/force.mp4"'
    in (run / "report/html/estimated.html").read_text()
  )
  assert missing_links(tmp_path) == []
  assert consolidate_pages(run) == []


def test_future_page_writes_use_same_layout(tmp_path):
  (tmp_path / "metrics").mkdir()
  (tmp_path / "metrics/case.csv").touch()
  write_page(tmp_path, "case.html", '<a href="metrics/case.csv">CSV</a>')
  write_page(tmp_path, "index.html", '<a href="case.html">评估</a>')
  assert missing_links(tmp_path) == []
  assert not list(tmp_path.glob("*.html"))


def test_migration_refuses_overwrite_and_symlinks(tmp_path):
  (tmp_path / "index.html").write_text("old")
  (tmp_path / "report/html").mkdir(parents=True)
  (tmp_path / "report/html/index.html").write_text("new")
  with pytest.raises(FileExistsError):
    consolidate_pages(tmp_path)
  assert (tmp_path / "index.html").read_text() == "old"
  (tmp_path / "index.html").unlink()
  (tmp_path / "index.html").symlink_to(Path("report/html/index.html"))
  with pytest.raises(ValueError, match="symlink"):
    consolidate_pages(tmp_path)
