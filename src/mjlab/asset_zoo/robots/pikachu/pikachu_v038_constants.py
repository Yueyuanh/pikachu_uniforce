"""Pikachu V038 23-DOF asset, actuator and initial-state contract.

V038 是独立资产代际：URDF/MJCF 由 V038 导出重新转换，``q=0`` 是直腿姿态
（V037 把"站立微蹲"bake 进了关节零位），转轴方向、质量与惯量也全部重测。
零位、转轴与质量差异见 ``docs/pikachu_v038/pikachu_v038_zero_pose_diff.md``。

本文件是 V038 的唯一数值来源：电机契约、双足站立和四足爬行两种初始状态
都在这里显式给出，**不 import 其他代际的 constants**。新任务直接引用
:data:`BIPED_INIT_STATE` / :data:`CRAWL_INIT_STATE`，不要再到 task 层从
V035/V036/V037 借姿态或电机参数。
"""

import json
import math
from pathlib import Path

import mujoco

from mjlab import MJLAB_SRC_PATH
from mjlab.actuator import BuiltinPositionActuatorCfg
from mjlab.entity import EntityArticulationInfoCfg, EntityCfg
from mjlab.utils.actuator import ElectricActuator, reflected_inertia

##
# MJCF and assets.
##

ASSET_DIR = MJLAB_SRC_PATH / "asset_zoo/robots/pikachu/xmls/pikachu_v038"
PIKACHU_V038_XML: Path = ASSET_DIR / "mjcf/pikachu_v038_train.xml"


def get_spec() -> mujoco.MjSpec:
  """每次调用返回独立的 MuJoCo 规格。"""
  return mujoco.MjSpec.from_file(str(PIKACHU_V038_XML))


# 本版资产自己的构建产物（scripts/build/build_v038_train_xml.py 生成），
# 不是从其他代际继承的数值。
_GEOMETRY = json.loads((ASSET_DIR / "geometry.json").read_text())
# q=0（直腿）时 base_link 的高度，脚底 mesh 最低点 z=0。这是资产的几何
# 基准，不是训练站立高度；站立用下面的 BIPED_STAND_HEIGHT。
STAND_HEIGHT: float = float(_GEOMETRY["stand_height"])

##
# Actuator config.
##

# V038 未更换电机：髋/踝/臂 pitch·roll·yaw/肘/头用 DM-J4310，arm_yaw 与尾用
# DM-J3507。参数与 V036 使用的同型号数据表一致，但在本文件内复制成 V038
# 自己的常量，避免跨代际 import；将来换电机只改这里。
ROTOR_INERTIAS_J4310 = 2.206e-5
GEARS_J4310 = (1, 10, 1)
ARMATURE_J4310 = reflected_inertia(
  ROTOR_INERTIAS_J4310, GEARS_J4310[1] * GEARS_J4310[2]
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
ACTUATOR_J3507 = ElectricActuator(
  reflected_inertia=ARMATURE_J3507,
  velocity_limit=15.71,
  effort_limit=3.0,
)

NATURAL_FREQ = 10 * 2.0 * math.pi
DAMPING_RATIO = 2.0
STIFFNESS_J4310 = ARMATURE_J4310 * NATURAL_FREQ**2
STIFFNESS_J3507 = ARMATURE_J3507 * NATURAL_FREQ**2
DAMPING_J4310 = 2.0 * DAMPING_RATIO * ARMATURE_J4310 * NATURAL_FREQ
DAMPING_J3507 = 2.0 * DAMPING_RATIO * ARMATURE_J3507 * NATURAL_FREQ

PIKACHU_V038_ACTUATOR_J4310 = BuiltinPositionActuatorCfg(
  target_names_expr=(
    ".*_hip_pitch_joint",
    ".*_hip_roll_joint",
    ".*_hip_yaw_joint",
    ".*_knee_joint",
    ".*_ankle_joint",
    ".*_arm_pitch_joint",
    ".*_arm_roll_joint",
    ".*_elbow_joint",
    # 头部三轴不是同一型号：pitch/roll 用 J4310，yaw 用 J3507（硬件确认）。
    "head_pitch_joint",
    "head_roll_joint",
  ),
  stiffness=STIFFNESS_J4310,
  damping=DAMPING_J4310,
  effort_limit=ACTUATOR_J4310.effort_limit,
  armature=ACTUATOR_J4310.reflected_inertia,
)
PIKACHU_V038_ACTUATOR_J3507 = BuiltinPositionActuatorCfg(
  target_names_expr=(".*_arm_yaw_joint", "head_yaw_joint"),
  stiffness=STIFFNESS_J3507,
  damping=DAMPING_J3507,
  effort_limit=ACTUATOR_J3507.effort_limit,
  armature=ACTUATOR_J3507.reflected_inertia,
)
PIKACHU_V038_TAIL_ACTUATOR_J3507 = BuiltinPositionActuatorCfg(
  target_names_expr=("tail_.*_joint",),
  stiffness=STIFFNESS_J3507,
  damping=DAMPING_J3507,
  effort_limit=ACTUATOR_J3507.effort_limit,
  armature=ACTUATOR_J3507.reflected_inertia,
)
ARTICULATION = EntityArticulationInfoCfg(
  actuators=(
    PIKACHU_V038_ACTUATOR_J4310,
    PIKACHU_V038_ACTUATOR_J3507,
    PIKACHU_V038_TAIL_ACTUATOR_J3507,
  ),
  soft_joint_pos_limit_factor=0.95,
)

# 遥测/T-N 曲线上"这个关节是哪种电机"的唯一来源（按第一条匹配生效）。
ACTUATOR_GROUPS = (
  (
    r".*(hip_pitch|hip_roll|hip_yaw|knee|ankle|arm_pitch|arm_roll|elbow)_joint"
    r"|head_(pitch|roll)_joint",
    ACTUATOR_J4310,
  ),
  (r".*_arm_yaw_joint|head_yaw_joint", ACTUATOR_J3507),
  (r"tail_.*_joint", ACTUATOR_J3507),
)

##
# Joint names and policy ordering.
##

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

##
# Initial states.
##

# 22.5 cm standing pose solved against V038 forward kinematics and whole-body COM.
# The nominal sole planes are horizontal; x(COM) equals the midpoint of the
# left/right foot sites. The y residual from asymmetric inertias is about 0.75 mm.
# The reset is 3 mm higher than the floor-contact pose to avoid penetration.
BIPED_STAND_HEIGHT = 0.225

BIPED_JOINT_POS = {
  "left_hip_pitch_joint": 0.374787768,
  "right_hip_pitch_joint": -0.374787768,
  "left_knee_joint": 0.71078933,
  "right_knee_joint": -0.71078933,
  "left_ankle_joint": -0.336001562,
  "right_ankle_joint": 0.336001562,
  "left_arm_roll_joint": -0.9250245035569946,
  "right_arm_roll_joint": 0.9250245035569946,
}

# V037 零位（微蹲，origin rpy 里 bake 的 -21.48°/+29.99°/-8.51°）在 V038 直腿
# 零位下对应的关节角。把 V037 记录的轨迹/策略目标加上这组偏移，即可在 V038 上
# 复现同一物理姿态（2026-11-26 实测 body 位置 x/z 残差 < 0.1 mm）。
V037_TO_V038_OFFSET: dict[str, float] = {
  "left_hip_pitch_joint": 0.37491,
  "right_hip_pitch_joint": -0.37491,
  "left_knee_joint": 0.52339,
  "right_knee_joint": -0.52339,
  "left_ankle_joint": -0.14848,
  "right_ankle_joint": 0.14848,
}

BIPED_INIT_STATE = EntityCfg.InitialStateCfg(
  pos=(0, 0, BIPED_STAND_HEIGHT + 0.003),
  joint_pos=dict(BIPED_JOINT_POS),
  joint_vel={".*": 0.0},
)

# 四足爬行：躯干前俯 1.4 rad（80.2°），23 个关节角由 V0375 的爬行姿态经
# 有界非线性 FK retarget 到 V038 得到（`xmls/pikachu_v038/crawl_pose.json`，
# 支撑点最大误差 2.0 mm）。**左右手臂严格镜像**（右臂四关节 = 左臂取反）：
# 不加这个约束时 IK 会解出“两肘一前一后”的姿态（2026-11-26 实测）。
#
# 高度 0.225951 m 是“最低支撑点刚好贴地”的几何高度：该姿态下左右肘部网格
# 同时触地，脚底悬空 3.2 mm；开局由 PD 与接触求解压到静平衡。
CRAWL_PITCH = 1.4
# (cos(p/2), 0, sin(p/2), 0)，即绕 y 轴（左右轴）正向前俯。
CRAWL_BASE_QUAT = (0.7648421872844885, 0.0, 0.644217687237691, 0.0)
CRAWL_RESET_HEIGHT = 0.225951

CRAWL_JOINT_POS = {
  "left_arm_pitch_joint": 2.121661438427789,
  "left_arm_roll_joint": -1.4922599999999997,
  "left_arm_yaw_joint": 1.6166112196597475,
  "left_elbow_joint": 0.4681524581383596,
  "right_arm_pitch_joint": -2.121661438427789,
  "right_arm_roll_joint": 1.4922599999999997,
  "right_arm_yaw_joint": -1.6166112196597475,
  "right_elbow_joint": -0.4681524581383596,
  "left_hip_pitch_joint": 1.7033138470381208,
  "left_hip_roll_joint": -0.0393454393081685,
  "left_hip_yaw_joint": -0.0873240526742511,
  "left_knee_joint": 0.8009024830443652,
  "left_ankle_joint": -0.49008780722755996,
  "right_hip_pitch_joint": -1.7033138388121138,
  "right_hip_roll_joint": 0.03934543792501358,
  "right_hip_yaw_joint": 0.08732404785458858,
  "right_knee_joint": -0.8009024868778738,
  "right_ankle_joint": 0.4900877776480414,
  "head_pitch_joint": -0.7461181,
  "head_roll_joint": 0.0,
  "head_yaw_joint": 0.0,
  "tail_pitch_joint": -2.007128639793479,
  "tail_yaw_joint": 0.0,
}

# 爬行姿态把尾巴压到 -115°，超出站立 MJCF 的 [-70°, +15°] 限位。task 用
# :data:`CRAWL_INIT_STATE` 时必须同时把 tail_pitch 的 range 改成这个区间，
# 否则关节在第一步就被拉回硬限位。
CRAWL_TAIL_PITCH_RANGE = (math.radians(-130.0), math.radians(-100.0))

CRAWL_INIT_STATE = EntityCfg.InitialStateCfg(
  pos=(0, 0, CRAWL_RESET_HEIGHT),
  rot=CRAWL_BASE_QUAT,
  joint_pos=dict(CRAWL_JOINT_POS),
  joint_vel={".*": 0.0},
)

__all__ = (
  "ACTUATOR_GROUPS",
  "ARTICULATION",
  "ASSET_DIR",
  "BIPED_INIT_STATE",
  "BIPED_JOINT_POS",
  "BIPED_STAND_HEIGHT",
  "CRAWL_BASE_QUAT",
  "CRAWL_INIT_STATE",
  "CRAWL_JOINT_POS",
  "CRAWL_PITCH",
  "CRAWL_RESET_HEIGHT",
  "CRAWL_TAIL_PITCH_RANGE",
  "PIKACHU_V038_ACTUATOR_J3507",
  "PIKACHU_V038_ACTUATOR_J4310",
  "PIKACHU_V038_TAIL_ACTUATOR_J3507",
  "PIKACHU_V038_XML",
  "POLICY_ACTION_JOINT_NAMES",
  "POLICY_OBSERVATION_JOINT_NAMES",
  "STAND_HEIGHT",
  "V037_TO_V038_OFFSET",
  "get_spec",
)
