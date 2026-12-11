"""pikachu_v038 本地训练组件：assets。"""

import math
from dataclasses import replace
from pathlib import Path

import mujoco

from mjlab import MJLAB_SRC_PATH
from mjlab.actuator import BuiltinPositionActuatorCfg
from mjlab.entity import EntityArticulationInfoCfg, EntityCfg
from mjlab.utils.actuator import ElectricActuator, reflected_inertia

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

BASE_ACTUATOR_J4310 = BuiltinPositionActuatorCfg(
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
BASE_ACTUATOR_J4340 = BuiltinPositionActuatorCfg(
  target_names_expr=(".*_knee_joint",),
  stiffness=STIFFNESS_J4340,
  damping=DAMPING_J4340,
  effort_limit=ACTUATOR_J4340.effort_limit,
  armature=ACTUATOR_J4340.reflected_inertia,
)
BASE_ACTUATOR_J3507 = BuiltinPositionActuatorCfg(
  target_names_expr=(".*_arm_yaw_joint", ".*_elbow_joint"),
  stiffness=STIFFNESS_J3507,
  damping=DAMPING_J3507,
  effort_limit=ACTUATOR_J3507.effort_limit,
  armature=ACTUATOR_J3507.reflected_inertia,
)


ASSET_DIR = MJLAB_SRC_PATH / "asset_zoo/robots/pikachu/xmls/pikachu_v038"
PIKACHU_V0375_XML: Path = ASSET_DIR / "mjcf/pikachu_v038_train.xml"


def get_spec() -> mujoco.MjSpec:
  return mujoco.MjSpec.from_file(str(PIKACHU_V0375_XML))


STAND_HEIGHT = float(0.22885755518061449)

# 膝改为 J4310，髋滚转保持 J4310。
PIKACHU_V0375_ACTUATOR_J4310 = replace(
  BASE_ACTUATOR_J4310,
  target_names_expr=(
    ".*_hip_pitch_joint",
    ".*_hip_roll_joint",
    ".*_hip_yaw_joint",
    # V0375：膝改由 J4310 驱动（V037 是 J4340）。
    ".*_knee_joint",
    ".*_ankle_joint",
    ".*_arm_pitch_joint",
    ".*_arm_roll_joint",
    # V037：肘由 J3507 改 J4310，V0375 继承。
    ".*_elbow_joint",
    "head_.*_joint",
  ),
)
PIKACHU_V0375_ACTUATOR_J3507 = replace(
  BASE_ACTUATOR_J3507,
  target_names_expr=(".*_arm_yaw_joint",),
)

PIKACHU_V0375_TAIL_ACTUATOR_J3507 = BuiltinPositionActuatorCfg(
  target_names_expr=("tail_.*_joint",),
  stiffness=STIFFNESS_J3507,
  damping=DAMPING_J3507,
  effort_limit=ACTUATOR_J3507.effort_limit,
  armature=ARMATURE_J3507,
)
ARTICULATION = EntityArticulationInfoCfg(
  actuators=(
    PIKACHU_V0375_ACTUATOR_J4310,
    PIKACHU_V0375_ACTUATOR_J3507,
    PIKACHU_V0375_TAIL_ACTUATOR_J3507,
  ),
  soft_joint_pos_limit_factor=0.95,
)

# MuJoCo joint/action order. V0375 inherits V037's 23-DOF contract verbatim so
# the policy interface stays comparable across the motor swap.
POLICY_ACTION_JOINT_NAMES = (
  "left_arm_pitch_joint",
  "left_arm_roll_joint",
  "left_arm_yaw_joint",
  "left_elbow_joint",
  "right_arm_pitch_joint",
  "right_arm_roll_joint",
  "right_arm_yaw_joint",
  "right_elbow_joint",
  "left_hip_pitch_joint",
  "left_hip_roll_joint",
  "left_hip_yaw_joint",
  "left_knee_joint",
  "left_ankle_joint",
  "right_hip_pitch_joint",
  "right_hip_roll_joint",
  "right_hip_yaw_joint",
  "right_knee_joint",
  "right_ankle_joint",
  "head_pitch_joint",
  "head_roll_joint",
  "head_yaw_joint",
  "tail_pitch_joint",
  "tail_yaw_joint",
)
POLICY_OBSERVATION_JOINT_NAMES = POLICY_ACTION_JOINT_NAMES
# 遥测/T-N 曲线上"这个关节是哪种电机"的唯一来源（按第一条匹配生效）。
ACTUATOR_GROUPS = (
  (
    r".*(hip_pitch|hip_roll|hip_yaw|knee|ankle|arm_pitch|arm_roll|elbow)_joint"
    r"|head_.*_joint",
    ACTUATOR_J4310,
  ),
  (r".*_arm_yaw_joint", ACTUATOR_J3507),
  (r"tail_.*_joint", ACTUATOR_J3507),
)
BIPED_KEYFRAME = EntityCfg.InitialStateCfg(
  pos=(0, 0, STAND_HEIGHT + 0.003),
  joint_pos={
    "left_arm_roll_joint": -0.9250245035569946,
    "right_arm_roll_joint": 0.9250245035569946,
  },
  joint_vel={".*": 0.0},
)

__all__ = (
  "ACTUATOR_GROUPS",
  "ARTICULATION",
  "ASSET_DIR",
  "BIPED_KEYFRAME",
  "PIKACHU_V0375_ACTUATOR_J3507",
  "PIKACHU_V0375_ACTUATOR_J4310",
  "PIKACHU_V0375_TAIL_ACTUATOR_J3507",
  "PIKACHU_V0375_XML",
  "POLICY_ACTION_JOINT_NAMES",
  "POLICY_OBSERVATION_JOINT_NAMES",
  "STAND_HEIGHT",
  "get_spec",
)
