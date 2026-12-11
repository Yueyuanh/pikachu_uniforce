"""pikachu_v038 本地训练组件：robot。"""

from mjlab.entity import EntityCfg
from mjlab.tasks.velocity.config.pikachu_v038._baseline.biped.assets import (
  FOOT_GEOMS,
  get_biped_robot_cfg,
)
from mjlab.utils.spec_config import CollisionCfg

ARM_GEOMS = r"(left|right)_(arm_(pitch|roll|yaw)|elbow)_link_collision"
LEG_GEOMS = r"(left|right)_(hip_(pitch|roll|yaw)|knee)_link_collision"
ARM_BODIES = r"(left|right)_(arm_(pitch|roll|yaw)|elbow)_link"
CLEARANCE_M = 0.01


def biped_robot_cfg() -> EntityCfg:
  cfg = get_biped_robot_cfg()
  # Ground bit=1, arm bit=2, leg bit=4. Arms meet only legs; feet alone meet
  # the ground. Every other mesh (torso, arm-arm, leg-leg) stays disabled so
  # the policy does not learn from spurious self contacts.
  cfg.collisions = (
    CollisionCfg(
      geom_names_expr=(FOOT_GEOMS, ARM_GEOMS, LEG_GEOMS),
      contype={FOOT_GEOMS: 1, ARM_GEOMS: 2, LEG_GEOMS: 4},
      conaffinity={FOOT_GEOMS: 1, ARM_GEOMS: 4, LEG_GEOMS: 2},
      condim=3,
      priority=1,
      friction=(0.8,),
      # MuJoCo 3.11 uses ``margin`` for detection and ``margin - gap`` for
      # solver inclusion. A positive margin would report near-misses before
      # impact, but MuJoCo Warp's MULTICCD rejects non-zero margins on
      # mesh/box pairs, so the distance signal is limited to contacts that
      # actually form: the cost then penalizes shallow penetration instead of
      # anticipating it. ``gap`` keeps the solver's own tolerance explicit.
      margin=0.0,
      gap={ARM_GEOMS: CLEARANCE_M, ".*": 0.0},
    ),
  )
  return cfg
