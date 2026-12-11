"""Pikachu V038 biped/crawl entities and calibrated initial poses."""

import json

import mujoco

from mjlab.asset_zoo.robots.pikachu.pikachu_v038_constants import (
  ARTICULATION,
  ASSET_DIR,
  BIPED_INIT_STATE,
  CRAWL_BASE_QUAT,
  CRAWL_RESET_HEIGHT,
  CRAWL_TAIL_PITCH_RANGE,
  get_spec,
)
from mjlab.entity import EntityCfg
from mjlab.utils.spec_config import CollisionCfg

FOOT_GEOMS = r"(left|right)_foot[1-5]_collision"
ARM_SUPPORT_GEOMS = r"(left|right)_elbow_link_collision"
ARM_OTHER_GEOMS = r"(left|right)_arm_(pitch|roll|yaw)_link_collision"
ARM_GEOMS = rf"({ARM_SUPPORT_GEOMS}|{ARM_OTHER_GEOMS})"
LEG_GEOMS = r"(left|right)_(hip_(pitch|roll|yaw)|knee)_link_collision"
SUPPORT_GEOMS = rf"({FOOT_GEOMS}|{ARM_SUPPORT_GEOMS})"
SUPPORT_SITES = ("left_hand", "right_hand", "left_foot", "right_foot")
HAND_SUPPORT_POS = {"left": (0.0, 0.06, 0.0), "right": (0.0, -0.06, 0.0)}

_CRAWL_POSE_DATA = json.loads((ASSET_DIR / "crawl_pose.json").read_text())
CRAWL_POSE = _CRAWL_POSE_DATA["joint_pos"]


def biped_robot_cfg() -> EntityCfg:
  return EntityCfg(
    spec_fn=get_spec,
    init_state=BIPED_INIT_STATE,
    articulation=ARTICULATION,
    collisions=(
      CollisionCfg(
        geom_names_expr=(FOOT_GEOMS, ARM_SUPPORT_GEOMS, ARM_OTHER_GEOMS, LEG_GEOMS),
        contype={
          FOOT_GEOMS: 1,
          ARM_SUPPORT_GEOMS: 3,
          ARM_OTHER_GEOMS: 2,
          LEG_GEOMS: 4,
        },
        conaffinity={
          FOOT_GEOMS: 1,
          ARM_SUPPORT_GEOMS: 5,
          ARM_OTHER_GEOMS: 4,
          LEG_GEOMS: 2,
        },
        condim=3,
        priority=1,
        friction=(0.8,),
        margin=0.0,
        gap=0.0,
      ),
    ),
  )


def crawl_spec() -> mujoco.MjSpec:
  spec = get_spec()
  spec.joint("tail_pitch_joint").range[:] = CRAWL_TAIL_PITCH_RANGE
  for side, pos in HAND_SUPPORT_POS.items():
    spec.body(f"{side}_elbow_link").add_site(name=f"{side}_hand", pos=pos, size=[0.003])
  return spec


def crawl_robot_cfg() -> EntityCfg:
  return EntityCfg(
    spec_fn=crawl_spec,
    init_state=EntityCfg.InitialStateCfg(
      pos=(0, 0, CRAWL_RESET_HEIGHT),
      rot=CRAWL_BASE_QUAT,
      joint_pos=CRAWL_POSE,
    ),
    articulation=ARTICULATION,
    collisions=(
      CollisionCfg(
        geom_names_expr=(
          FOOT_GEOMS,
          ARM_SUPPORT_GEOMS,
          ARM_OTHER_GEOMS,
          LEG_GEOMS,
          "base_link_collision",
        ),
        contype={
          FOOT_GEOMS: 1,
          ARM_SUPPORT_GEOMS: 3,
          ARM_OTHER_GEOMS: 2,
          LEG_GEOMS: 4,
          "base_link_collision": 1,
        },
        conaffinity={
          FOOT_GEOMS: 1,
          ARM_SUPPORT_GEOMS: 5,
          ARM_OTHER_GEOMS: 4,
          LEG_GEOMS: 2,
          "base_link_collision": 1,
        },
        condim=3,
        priority=1,
        friction=(0.8,),
        margin=0.0,
        gap=0.0,
      ),
    ),
  )
