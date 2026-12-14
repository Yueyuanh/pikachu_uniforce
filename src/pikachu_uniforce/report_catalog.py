"""Local report pages and an evidence catalog, without moving run artifacts."""

import html
import json
import os
import re
from pathlib import Path
from urllib.parse import unquote, urlsplit, urlunsplit


def page_dir(run):
  return Path(run) / "report/html"


def _relocate(text, source, destination, moves):
  def replace(match):
    attr, quote, value = match.groups()
    url = urlsplit(html.unescape(value))
    if url.scheme or url.netloc or not url.path or url.path.startswith("/"):
      return match.group(0)
    target = (source.parent / unquote(url.path)).resolve()
    target = moves.get(target, target)
    relative = os.path.relpath(target, destination.parent)
    value = urlunsplit(("", "", relative, url.query, url.fragment))
    return f"{attr}={quote}{html.escape(value, quote=True)}{quote}"

  return re.sub(r"""\b(href|src)=(["'])(.*?)\2""", replace, text)


def write_page(run, name, content):
  run = Path(run).resolve()
  if Path(name).name != name or not name.endswith(".html"):
    raise ValueError("page name must be a single HTML filename")
  destination = page_dir(run) / name
  destination.parent.mkdir(parents=True, exist_ok=True)
  names = {p.name for p in page_dir(run).glob("*.html")}
  names.update(p.name for p in run.glob("*.html"))
  names.add(name)
  moves = {(run / n).resolve(): page_dir(run) / n for n in names}
  destination.write_text(_relocate(content, run / name, destination, moves))
  return destination


def consolidate_pages(run):
  run = Path(run).resolve()
  sources = sorted(run.glob("*.html"))
  if not sources:
    return []
  if any(p.is_symlink() for p in sources):
    raise ValueError("refuse symlink report migration")
  if any(p.is_symlink() for p in (run / "report", page_dir(run))):
    raise ValueError("refuse symlink report destination")
  moves = {p.resolve(): page_dir(run) / p.name for p in sources}
  for destination in moves.values():
    if destination.exists():
      raise FileExistsError(destination)
  page_dir(run).mkdir(parents=True, exist_ok=True)
  for source, destination in moves.items():
    destination.write_text(_relocate(source.read_text(), source, destination, moves))
  for source in sources:
    source.unlink()
  for md in run.glob("*.md"):
    text = md.read_text()
    for source in sources:
      text = text.replace(f"]({source.name})", f"](report/html/{source.name})")
    md.write_text(text)
  return [{"from": str(a), "to": str(b)} for a, b in moves.items()]


def build_catalog(boundary):
  boundary = Path(boundary).resolve()
  rows = []
  for config in sorted(boundary.glob("*/3-pilot/*/config/run.json")):
    run = config.parent.parent
    record = json.loads(config.read_text())
    cells = []
    for source in ("oracle", "estimated"):
      p = run / f"metrics/selected_{source}_suite.json"
      if not p.exists():
        cells.append("待评估")
        continue
      d = json.loads(p.read_text())
      passed = sum(c["success"] for c in d["cases"])
      rmse = d.get("mean_rmse_mps")
      error = f"{rmse:.4f}" if rmse is not None else "无有效值"
      url = os.path.relpath(
        page_dir(run) / f"selected_{source}_evaluation.html", boundary
      )
      text = f"{passed}/{len(d['cases'])}；误差 {error} m/s"
      cells.append(f'<a href="{url}">{text}</a>')
    guide = page_dir(run) / "index.html"
    href = os.path.relpath(guide if guide.exists() else run / "README.md", boundary)
    mode = "双足" if record["mode"] == "biped" else "四足"
    experiment = run.parents[1].name
    role = "旧路线诊断"
    if experiment.endswith("e04"):
      role = "旧真实力/估计力对照"
    if experiment == "force-follow-crawl-e05":
      role = "旧四足估计闭环较优对照"
    if experiment.endswith("e07"):
      role = "旧路线末轮；未全部通过"
    rows.append(
      f'<tr><td>{mode}</td><td><a href="{href}">{html.escape(experiment)}</a>'
      f"<small>{html.escape(run.name)}</small></td><td>{role}</td>"
      + "".join(f"<td>{cell}</td>" for cell in cells)
      + "</tr>"
    )
  document = """<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>Pikachu 训练评估总览</title>
<style>body{font:16px system-ui;margin:32px auto;padding:0 24px;max-width:1300px;background:#f5f7fa;color:#243044}
table{border-collapse:collapse;width:100%;background:white}td,th{padding:14px;text-align:left;border-bottom:1px solid #ddd}
a{color:#155cc0}small{display:block;color:#666;margin-top:5px}.note{padding:18px;background:#e5efff;border-radius:10px}</style>
<h1>Pikachu 训练与评估总览</h1>
<p class="note">当前路线：UniFP 历史估力 + 冻结原始行走策略。新路线待实现。下表为 E01–E07 历史结果，均为诊断对象。
通过数按每个场景完整验收计算；误差为既有 suite 汇总，详细值见各场景。每轮页面、曲线、视频与播放说明集中在 report/html/。</p>
<p>真实力：用仿真施加的力生成速度。估计力：用估计器输出的力生成速度。奖励和评估目标均由真实力计算。</p>
<table><thead><tr><th>姿态</th><th>实验与详细报告</th><th>用途</th><th>真实力控制</th><th>估计力控制</th></tr></thead><tbody>"""
  target = boundary / "index.html"
  target.write_text(document + "".join(rows) + "</tbody></table></html>")
  return target


def missing_links(boundary):
  missing = []
  for page in Path(boundary).rglob("*.html"):
    for value in re.findall(r"""(?:href|src)=["']([^"']*)["']""", page.read_text()):
      url = urlsplit(html.unescape(value))
      if url.scheme or url.netloc or not url.path or url.path.startswith("/"):
        continue
      target = (page.parent / unquote(url.path)).resolve()
      if not target.exists():
        missing.append({"page": str(page), "target": str(target)})
  return missing
