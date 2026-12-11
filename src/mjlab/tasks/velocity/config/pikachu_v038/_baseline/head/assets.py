"""pikachu_v038 本地训练组件：assets。"""

import math
from pathlib import Path

import mujoco

from mjlab import MJLAB_SRC_PATH
from mjlab.actuator import BuiltinPositionActuatorCfg
from mjlab.entity import EntityArticulationInfoCfg, EntityCfg
from mjlab.utils.actuator import ElectricActuator, reflected_inertia
from mjlab.utils.spec_config import CollisionCfg

##
# MJCF and assets.
##

ASSET_DIR = MJLAB_SRC_PATH / "asset_zoo/robots/pikachu/xmls/pikachu_v038"
PIKACHU_V036_XML: Path = ASSET_DIR / "mjcf/pikachu_v038_train.xml"


def get_spec() -> mujoco.MjSpec:
  """每次调用返回独立的 MuJoCo 规格。"""
  return mujoco.MjSpec.from_file(str(PIKACHU_V036_XML))


##
# Actuator config.
##

ROTOR_INERTIAS_J4310 = 2.206e-5
GEARS_J4310 = (1, 10, 1)
ARMATURE_J4310 = reflected_inertia(
  ROTOR_INERTIAS_J4310, GEARS_J4310[1] * GEARS_J4310[2]
)

# TODO(datasheet): 4340 转子惯量未公布，暂按 4310 的 4 倍估算。
ROTOR_INERTIAS_J4340 = 8.8e-5
GEARS_J4340 = (1, 10, 1)
ARMATURE_J4340 = reflected_inertia(
  ROTOR_INERTIAS_J4340, GEARS_J4340[1] * GEARS_J4340[2]
)

ROTOR_INERTIAS_J3507 = 6.69169e-6
GEARS_J3507 = (1, 7.0, 3.0)
ARMATURE_J3507 = reflected_inertia(
  ROTOR_INERTIAS_J3507, GEARS_J3507[1] * GEARS_J3507[2]
)

ACTUATOR_J4310 = ElectricActuator(
  reflected_inertia=ARMATURE_J4310,
  velocity_limit=12.57,
  effort_limit=12.5,
)
ACTUATOR_J4340 = ElectricActuator(
  reflected_inertia=ARMATURE_J4340,
  velocity_limit=3.7699111843,  # 36 rpm
  effort_limit=40.0,  # 峰值
)
ACTUATOR_J3507 = ElectricActuator(
  reflected_inertia=ARMATURE_J3507,
  velocity_limit=15.71,
  effort_limit=3.0,
)

NATURAL_FREQ = 10 * 2.0 * math.pi
DAMPING_RATIO = 2.0
STIFFNESS_J4310 = ARMATURE_J4310 * NATURAL_FREQ**2
STIFFNESS_J4340 = ARMATURE_J4340 * NATURAL_FREQ**2
STIFFNESS_J3507 = ARMATURE_J3507 * NATURAL_FREQ**2
DAMPING_J4310 = 2.0 * DAMPING_RATIO * ARMATURE_J4310 * NATURAL_FREQ
DAMPING_J4340 = 2.0 * DAMPING_RATIO * ARMATURE_J4340 * NATURAL_FREQ
DAMPING_J3507 = 2.0 * DAMPING_RATIO * ARMATURE_J3507 * NATURAL_FREQ

PIKACHU_V036_ACTUATOR_J4310 = BuiltinPositionActuatorCfg(
  target_names_expr=(
    ".*_hip_pitch_joint",
    ".*_hip_roll_joint",
    ".*_hip_yaw_joint",
    ".*_ankle_joint",
    ".*_arm_pitch_joint",
    ".*_arm_roll_joint",
    "head_.*_joint",
  ),
  stiffness=STIFFNESS_J4310,
  damping=DAMPING_J4310,
  effort_limit=ACTUATOR_J4310.effort_limit,
  armature=ACTUATOR_J4310.reflected_inertia,
)
PIKACHU_V036_ACTUATOR_J4340 = BuiltinPositionActuatorCfg(
  target_names_expr=(".*_knee_joint",),
  stiffness=STIFFNESS_J4340,
  damping=DAMPING_J4340,
  effort_limit=ACTUATOR_J4340.effort_limit,
  armature=ACTUATOR_J4340.reflected_inertia,
)
PIKACHU_V036_ACTUATOR_J3507 = BuiltinPositionActuatorCfg(
  target_names_expr=(".*_arm_yaw_joint", ".*_elbow_joint"),
  stiffness=STIFFNESS_J3507,
  damping=DAMPING_J3507,
  effort_limit=ACTUATOR_J3507.effort_limit,
  armature=ACTUATOR_J3507.reflected_inertia,
)

##
# Keyframe config.
##

# qpos 全 0 时 base_link 的实测高度（CAD 零位：hip 20°/knee 20°/ankle 10°
# 相对完全直立，鞋底刚好贴地）。见 geometry.json。
STAND_HEIGHT = 0.22885755518061449
# V036 的 shoulder body frame 相对 V035 旋转，必须按 V036 自身 FK 取符号：
# 左 -53°、右 +53° 时两侧 elbow mesh 都位于肩下方且高度镜像；反号会举臂。
BIPED_KEYFRAME = EntityCfg.InitialStateCfg(
  pos=(0, 0, STAND_HEIGHT + 0.003),
  joint_pos={
    "left_arm_roll_joint": math.radians(-53),
    "right_arm_roll_joint": math.radians(53),
  },
  joint_vel={".*": 0.0},
)

##
# Collision config.
##

FOOT_GEOMS = r"(left|right)_foot[1-5]_collision"
FEET_ONLY_COLLISION = CollisionCfg(
  geom_names_expr=(FOOT_GEOMS,),
  contype=1,
  conaffinity=1,
  condim=3,
  priority=1,
  friction=(0.8,),
)

##
# Final config.
##

ARTICULATION = EntityArticulationInfoCfg(
  actuators=(
    PIKACHU_V036_ACTUATOR_J4310,
    PIKACHU_V036_ACTUATOR_J4340,
    PIKACHU_V036_ACTUATOR_J3507,
  ),
  soft_joint_pos_limit_factor=0.95,
)


def get_biped_robot_cfg() -> EntityCfg:
  return EntityCfg(
    spec_fn=get_spec,
    init_state=BIPED_KEYFRAME,
    articulation=ARTICULATION,
    collisions=(FEET_ONLY_COLLISION,),
  )


##
# Joint names and policy ordering.
##

DRIVEN_KINDS = (
  "hip_pitch",
  "hip_roll",
  "hip_yaw",
  "knee",
  "ankle",
  "arm_pitch",
  "arm_roll",
  "arm_yaw",
  "elbow",
  "head_pitch",
  "head_roll",
  "head_yaw",
)
JOINT_NAMES = (
  "left_hip_pitch_joint",
  "left_hip_roll_joint",
  "left_hip_yaw_joint",
  "left_knee_joint",
  "left_ankle_joint",
  "left_arm_pitch_joint",
  "left_arm_roll_joint",
  "left_arm_yaw_joint",
  "left_elbow_joint",
  "right_hip_pitch_joint",
  "right_hip_roll_joint",
  "right_hip_yaw_joint",
  "right_knee_joint",
  "right_ankle_joint",
  "right_arm_pitch_joint",
  "right_arm_roll_joint",
  "right_arm_yaw_joint",
  "right_elbow_joint",
  "head_pitch_joint",
  "head_roll_joint",
  "head_yaw_joint",
)

# 策略动作顺序：右腿、左腿、右臂、左臂。
POLICY_ACTION_JOINT_NAMES = (
  "right_hip_pitch_joint",
  "right_hip_roll_joint",
  "right_hip_yaw_joint",
  "right_knee_joint",
  "right_ankle_joint",
  "left_hip_pitch_joint",
  "left_hip_roll_joint",
  "left_hip_yaw_joint",
  "left_knee_joint",
  "left_ankle_joint",
  "right_arm_pitch_joint",
  "right_arm_roll_joint",
  "right_arm_yaw_joint",
  "right_elbow_joint",
  "left_arm_pitch_joint",
  "left_arm_roll_joint",
  "left_arm_yaw_joint",
  "left_elbow_joint",
  "head_pitch_joint",
  "head_roll_joint",
  "head_yaw_joint",
)

# V036 has no passive joints; observation and action joint sets are identical.
POLICY_OBSERVATION_JOINT_NAMES = POLICY_ACTION_JOINT_NAMES

ACTUATOR_GROUPS = (
  (r".*_knee_joint", ACTUATOR_J4340),
  (
    r".*(hip_pitch|hip_roll|hip_yaw|ankle|arm_pitch|arm_roll)_joint|head_.*_joint",
    ACTUATOR_J4310,
  ),
  (r".*(arm_yaw|elbow)_joint", ACTUATOR_J3507),
)
