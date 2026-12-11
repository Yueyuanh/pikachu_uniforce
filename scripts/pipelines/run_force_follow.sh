#!/usr/bin/env bash
set -euo pipefail
project_root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)
cd "$project_root"
export PYTHONPATH="$project_root/src"
export MUJOCO_GL=egl
export PYTHONUNBUFFERED=1
exec uv run --no-sync python -m pikachu_uniforce.supervisor --config configs/pipeline.json
