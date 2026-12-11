"""pikachu_v038 本地训练组件：robot。"""

import math

import mujoco

from mjlab.entity import EntityCfg
from mjlab.tasks.velocity.config.pikachu_v038._baseline.crawl.robot import (
  HAND_SUPPORT_POS,
  PITCH,
  TORSO_BOX_HALF_SIZE,
  TORSO_BOX_POS,
)
from mjlab.tasks.velocity.config.pikachu_v038._baseline.crawl.robot import (
  JOINT_POSE as V035_CRAWL_POSE,
)
from mjlab.tasks.velocity.config.pikachu_v038._baseline.head.assets import (
  ARTICULATION,
  BIPED_KEYFRAME,
  FOOT_GEOMS,
  get_spec,
)
from mjlab.utils.spec_config import CollisionCfg

ARM_GEOMS = r"(left|right)_(arm_(pitch|roll|yaw)|elbow)_link_collision"
LEG_GEOMS = r"(left|right)_(hip_(pitch|roll|yaw)|knee)_link_collision"
ARM_BODIES = r"(left|right)_(arm_(pitch|roll|yaw)|elbow)_link"
SUPPORT_GEOMS = r"(left|right)_(foot[1-5]|elbow_link|hand)_collision"
SUPPORT_SITES = ("left_hand", "right_hand", "left_foot", "right_foot")
CLEARANCE_M = 0.01

HEAD_JOINTS = ("head_pitch_joint", "head_roll_joint", "head_yaw_joint")
CRAWL_HEAD_TARGET = (-math.pi / 4.0, 0.0, 0.0)
CRAWL_RESET_HEIGHT = 0.22213926560553537
CRAWL_ARM_PITCH = math.radians(112.39661547)


def biped_robot_cfg() -> EntityCfg:
  """V036 biped with feet-ground and selective arm-leg collisions."""
  return EntityCfg(
    spec_fn=get_spec,
    init_state=BIPED_KEYFRAME,
    articulation=ARTICULATION,
    collisions=(
      CollisionCfg(
        geom_names_expr=(FOOT_GEOMS, ARM_GEOMS, LEG_GEOMS),
        contype={FOOT_GEOMS: 1, ARM_GEOMS: 2, LEG_GEOMS: 4},
        conaffinity={FOOT_GEOMS: 1, ARM_GEOMS: 4, LEG_GEOMS: 2},
        condim=3,
        priority=1,
        friction=(0.8,),
        margin=0.0,
        gap={ARM_GEOMS: CLEARANCE_M, ".*": 0.0},
      ),
    ),
  )


def crawl_spec() -> mujoco.MjSpec:
  spec = get_spec()
  for side, pos in HAND_SUPPORT_POS.items():
    spec.body(f"{side}_elbow_link").add_site(name=f"{side}_hand", pos=pos, size=[0.003])
  spec.body("base_link").add_geom(
    name="crawl_torso_collision",
    type=mujoco.mjtGeom.mjGEOM_BOX,
    pos=list(TORSO_BOX_POS),
    size=list(TORSO_BOX_HALF_SIZE),
    mass=0,
    group=3,
  )
  return spec


def crawl_robot_cfg() -> EntityCfg:
  pose = dict(V035_CRAWL_POSE)
  # V036 has a second shoulder IK branch that preserves the original forward
  # hand position while keeping roll continuous with the biped pose.  Pitch and
  # roll must change together; merely flipping their signs folds the arms under
  # the torso instead of extending them forward.
  pose.update(
    {
      "left_arm_pitch_joint": CRAWL_ARM_PITCH,
      "left_arm_roll_joint": -abs(V035_CRAWL_POSE["left_arm_roll_joint"]),
      "right_arm_pitch_joint": -CRAWL_ARM_PITCH,
      "right_arm_roll_joint": abs(V035_CRAWL_POSE["right_arm_roll_joint"]),
    }
  )
  pose.update(dict(zip(HEAD_JOINTS, CRAWL_HEAD_TARGET, strict=True)))
  return EntityCfg(
    spec_fn=crawl_spec,
    init_state=EntityCfg.InitialStateCfg(
      pos=(0, 0, CRAWL_RESET_HEIGHT),
      rot=(math.cos(PITCH / 2), 0, math.sin(PITCH / 2), 0),
      joint_pos=pose,
    ),
    articulation=ARTICULATION,
    collisions=(
      CollisionCfg(
        geom_names_expr=(SUPPORT_GEOMS, "crawl_torso_collision"),
        contype=1,
        conaffinity=1,
        condim=3,
        priority=1,
        friction=(0.8,),
      ),
    ),
  )
