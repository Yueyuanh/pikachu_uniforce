"""Copy the V038 training dependency slice; leave source repository untouched."""

import json
import shutil
import subprocess
from pathlib import Path

root = Path(__file__).resolve().parents[2]
source = root.parents[1] / "mjlab_pikachu"
ignore = shutil.ignore_patterns("__pycache__", "*.pyc", "MUJOCO_LOG.TXT")
paths = [
  "__init__.py",
  "actuator",
  "entity",
  "envs",
  "managers",
  "rl",
  "scene",
  "sensor",
  "sim",
  "terrains",
  "utils",
  "viewer",
  "stability",
  "tasks/registry.py",
  "tasks/pikachu_metrics.py",
  "tasks/pikachu_foot_telemetry.py",
  "tasks/velocity/mdp",
  "tasks/velocity/rl",
  "tasks/velocity/velocity_env_cfg.py",
  "tasks/velocity/config/pikachu_v038",
  "asset_zoo/robots/pikachu/pikachu_v038_constants.py",
  "asset_zoo/robots/pikachu/xmls/pikachu_v038/mjcf",
  "asset_zoo/robots/pikachu/xmls/pikachu_v038/meshes",
  "asset_zoo/robots/pikachu/xmls/pikachu_v038/geometry.json",
  "asset_zoo/robots/pikachu/xmls/pikachu_v038/crawl_pose.json",
]
for rel in paths:
  src = source / "src/mjlab" / rel
  dst = root / "src/mjlab" / rel
  dst.parent.mkdir(parents=True, exist_ok=True)
  if src.is_dir():
    shutil.copytree(src, dst, ignore=ignore)
  else:
    shutil.copy2(src, dst)
for rel in [
  "tasks",
  "tasks/velocity",
  "tasks/velocity/config",
  "tasks/velocity/config/pikachu_v038",
  "asset_zoo",
  "asset_zoo/robots",
  "asset_zoo/robots/pikachu",
]:
  (root / "src/mjlab" / rel / "__init__.py").write_text("")
for rel in ["LICENSE", "uv.lock"]:
  shutil.copy2(source / rel, root / rel)
shutil.copytree(root.parents[1] / "mjlab/spec", root / "spec")
(root / "vendor_manifest.json").write_text(
  json.dumps(
    {
      "source_repository": "mjlab_pikachu",
      "source_commit": subprocess.check_output(
        ["git", "-C", str(source), "rev-parse", "HEAD"], text=True
      ).strip(),
      "paths": paths,
      "omitted": [
        "other robot generations",
        "tracking",
        "motion datasets",
        "logs",
        "pre_train",
      ],
      "adaptations": [
        "explicit task registration",
        "offscreen-only viewer exports",
        "local package root",
      ],
      "file_hash_policy": "omitted by explicit user instruction",
    },
    indent=2,
  )
  + "\n"
)
# Offscreen rendering does not require interactive viewer imports and their motion stack.
(root / "src/mjlab/viewer/__init__.py").write_text(
  "from .offscreen_renderer import OffscreenRenderer as OffscreenRenderer\n"
  "from .viewer_config import ViewerConfig as ViewerConfig\n"
)
parents = {
  "biped": ("biped-stand-hold-e08-23dof", "E08-R01-26-11-30", "model_999.pt"),
  "crawl": ("crawl-posture-refine-e03-23dof", "E03-R01-26-12-07", "model_2250.pt"),
}
for mode, (experiment, run, model) in parents.items():
  src = source / "pre_train/rsl_rl/pikachu_v038/pilot/velocity-flat" / experiment / run
  dst = root / "inputs" / mode
  (dst / "config").mkdir(parents=True)
  shutil.copy2(src / model, dst / "parent.pt")
  for name in ["agent.yaml", "env.yaml"]:
    shutil.copy2(src / "config" / name, dst / "config" / name)
  (dst / "source.json").write_text(
    json.dumps({"source": str(src.relative_to(source) / model), "mode": mode}, indent=2)
    + "\n"
  )
print("V038 core and two explicitly selected parents copied")
