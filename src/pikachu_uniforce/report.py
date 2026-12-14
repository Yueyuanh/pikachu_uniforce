"""Regenerate T/C figures and one navigable evidence page from local records."""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

from .report_catalog import build_catalog, page_dir, write_page


def main():
  p = argparse.ArgumentParser()
  p.add_argument("--run-dir", type=Path, required=True)
  args = p.parse_args()
  run = args.run_dir
  figures = run / "report/figures"
  figures.mkdir(parents=True, exist_ok=True)
  accumulator = EventAccumulator(str(run / "tensorboard"))
  accumulator.Reload()
  tags = accumulator.Tags()["scalars"]
  groups = {
    "T1_training_overview": ["Train/mean_reward", "Train/mean_episode_length"],
    "T2_training_health": [
      t
      for t in tags
      if any(k in t.lower() for k in ["loss", "entropy", "std", "learning_rate"])
    ][:6],
  }
  for name, selected in groups.items():
    selected = [t for t in selected if t in tags]
    if not selected:
      continue
    fig, axes = plt.subplots(
      len(selected), 1, figsize=(10, 3 * len(selected)), squeeze=False
    )
    for tag, ax in zip(selected, axes[:, 0], strict=True):
      samples = accumulator.Scalars(tag)
      ax.plot([x.step for x in samples], [x.value for x in samples])
      ax.set_title(tag)
      ax.set_xlabel("Policy update")
    fig.suptitle(f"{name} / training telemetry")
    fig.tight_layout()
    fig.savefig(figures / f"{name}.png")
    plt.close(fig)
  summaries = [
    json.loads(x.read_text())
    for x in sorted((run / "metrics").glob("candidate_*_suite.json"))
  ]
  if summaries:
    fig, ax = plt.subplots(figsize=(9, 4))
    for source in sorted({x.get("source", "oracle") for x in summaries}):
      group = sorted(
        (x for x in summaries if x.get("source", "oracle") == source),
        key=lambda x: int(x["label"].split("_")[1]),
      )
      ax.plot(
        [int(x["label"].split("_")[1]) for x in group],
        [
          x["mean_rmse_mps"] if x["mean_rmse_mps"] is not None else float("nan")
          for x in group
        ],
        marker="o",
        label=source,
      )
    ax.legend()
    ax.set(
      xlabel="Checkpoint iteration",
      ylabel="Velocity RMSE (m/s)",
      title="C1 / force-follow-v1; fall counts retained in JSON",
    )
    fig.tight_layout()
    fig.savefig(figures / "C1_checkpoint_score.png")
    plt.close(fig)
  links = "".join(
    f'<li><a href="{x.name}">{x.stem}</a></li>'
    for x in sorted(page_dir(run).glob("*_evaluation.html"))
  )
  imgs = "".join(
    f'<img width="900" src="report/figures/{x.name}">'
    for x in sorted(figures.glob("[TC]*.png"))
  )
  write_page(
    run,
    "index.html",
    '<!doctype html><meta charset="utf-8"><title>Pikachu UniForce</title>'
    "<style>body{font:16px system-ui;margin:40px auto;max-width:1000px}img{max-width:100%}</style>"
    "<h1>能力 A 训练与评估</h1><p>结果以各评估页及 metrics 原始记录为准。</p><ul>"
    + links
    + "</ul>"
    + imgs,
  )
  print("Report", page_dir(run) / "index.html")

  from .play_records import write_play_instructions

  write_play_instructions(run)
  if run.parents[2].name == "interaction-flat":
    build_catalog(run.parents[2])


if __name__ == "__main__":
  main()
