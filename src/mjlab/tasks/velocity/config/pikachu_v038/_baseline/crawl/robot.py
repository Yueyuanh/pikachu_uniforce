"""pikachu_v038 本地训练组件：robot。"""

import math

import mujoco

from mjlab.entity import EntityCfg
from mjlab.tasks.velocity.config.pikachu_v038._baseline.biped.assets import (
  ARTICULATION,
  FOOT_GEOMS,
  get_spec,
)
from mjlab.utils.spec_config import CollisionCfg

# 躯干俯仰 1.4 rad。两个高度都用实测值：
#   RESET_HEIGHT  —— 18 关节到位、足底与肘部网格刚好触地时的几何高度；
#   HEIGHT        —— 同一姿态被训练用 PD 压 60 s 后的静平衡高度（height_error 用）。
# reset 落在几何高度上：足底此刻零间距，随后被 PD 压下 2.0 mm 到静平衡，
# 不会像旧姿态那样一开局就穿地（旧姿态肘部穿地 32 mm，首帧 4 倍体重冲击）。
PITCH = 1.4
RESET_HEIGHT = 0.221967
HEIGHT = 0.22000
HAND_RADIUS = 0.016

# 接触列序 = 传感器 primary 的 body 顺序 = [左肘(前左), 右肘(前右),
# 左踝(后左), 右踝(后右)]。v035 的 body 顺序是「左臂 → 右臂 → 左腿 → 右腿」，
# 与 v033（腿在前、臂在后）不同，所以 site 列表必须跟着换，否则
# swing_height / feet_slip 会把前掌当后掌。
SUPPORT_SITES = ("left_hand", "right_hand", "left_foot", "right_foot")
SUPPORT_GEOMS = r"(left|right)_(foot[1-5]|elbow_link|hand)_collision"

HAND_SUPPORT_POS = {
  "left": (0.0, 0.06, 0.0),
  "right": (0.0, -0.06, 0.0),
}

# 18 关节姿态（已含左右镜像符号）。后腿从「knee = -21.2° 超伸」改成
# 「knee = +16.0° 屈曲」：膝关节相对髋-踝连线的外凸量 8 mm → 39.5 mm，
# 静平衡时小腿与竖直夹角 -34.3°，肉眼能看出弯。
#
# 解算约束：足底水平（sole_pitch = 躯干俯仰 - hip_pitch + knee + ankle）、
# 足底贴地、肘部网格刚好触地。代价是脚掌比旧姿态往前挪了约 8.5 cm
# （x -0.099 → -0.012）：足底水平 + 屈膝 + 踝背屈 三个约束一起把脚钉在
# 髋部正下方。
#
# arm_roll 固定在 -85°（右侧 +85°，镜像对称），elbow 固定在 0°（手臂伸直）。
# arm_yaw 固定在 ±90°：它绕上臂长轴扭转小臂，把肘关节的铰链轴从「左右方向」
# 转到「前后方向」。实测（scripts/archive/v035/probe_v035_crawl_pose.py 的 FK）肘角 −23°
# 时左手 site 从 (0.286, 0.102, 0.044) 移到 (0.301, 0.102, 0.063)：y 不变、
# x +15 mm、z +19 mm，即小臂在前-上方向摆动。这就是四足爬行需要的「小臂
# 前后活动、配合腿部摆动」；不转 yaw 时肘只能把前掌往侧面/上下抬。
# 关节限位已从 ±90° 放宽到 ±135°（MJCF / URDF / robot_config 同步），
# 否则 90° 会骑在硬限位上，软限位（×0.95 = 85.5°）每步都罚。
# arm_pitch 仍由「足底贴地 + 肘部网格触地」解出来：
# 目标 -58.5°，PD 静平衡落 -52.1°。肘伸直后手臂更长，所以 arm_pitch 反而
# 比屈肘版本（-69.2°）浅了 10.7°；把 arm_pitch 再往深压会够不到地
# （-75° 目标下足底要浮空 14 mm 才自洽），因此这里不设 arm_pitch 目标。
#
# arm_pitch 关节限位已从 ±90° 放宽到 ±135°（MJCF / URDF / robot_config 同步），
# 只是给训练留可动范围，reset 姿态不受影响。
#
# 稳定边界随手臂一起变：手臂下转后，同样的腿部解不再稳（踝目标 -25° 的
# 版本 60 s 内足底倾角爬到 1.3°）。最终踝目标取 -20°，再 +5° 的余量给
# 训练期摆动用。
#
# 静平衡（训练 PD 压 60 s）实测：base 0.22000 m，足底倾角左 0.19° / 右 0.17°
# （80 mm 鞋底前后差 0.25 mm），踝稳定在 -24.2°，距软限位 -42.7° 还有 18.5°。
# 数值由 scripts/archive/v035/calibrate_v035_crawl.py 复现。
JOINT_POSE = {
  "left_arm_pitch_joint": -1.028201,
  "left_arm_roll_joint": -1.4835298641951802,
  "left_arm_yaw_joint": 1.5707963267948966,
  "left_elbow_joint": 0.0,
  "left_hip_pitch_joint": 1.327922,
  "left_hip_roll_joint": -0.018688,
  "left_hip_yaw_joint": -0.066052,
  "left_knee_joint": 0.278583,
  "left_ankle_joint": -0.34906585039886584,
  "right_arm_pitch_joint": 1.028201,
  "right_arm_roll_joint": 1.4835298641951802,
  "right_arm_yaw_joint": -1.5707963267948966,
  "right_elbow_joint": 0.0,
  "right_hip_pitch_joint": -1.327922,
  "right_hip_roll_joint": 0.018688,
  "right_hip_yaw_joint": 0.066052,
  "right_knee_joint": -0.278583,
  "right_ankle_joint": 0.34906585039886584,
}

# 躯干碰撞箱：整块 base_link 网格的包围盒（以 base_link 为原点）是
# x [-0.059, 0.074]、y ±0.051、z [-0.037, 0.207]。箱子取内接的保守尺寸，
# 只负责「身体不能穿地」这一件事，不参与任何自碰撞。
TORSO_BOX_POS = (0.0075, 0.0, 0.0866)
TORSO_BOX_HALF_SIZE = (0.0665, 0.05, 0.09)


def crawl_spec() -> mujoco.MjSpec:
  spec = get_spec()
  # 只加参考 site；接触由 elbow_link_collision 网格提供（与 v033 相同）。
  for side, pos in HAND_SUPPORT_POS.items():
    spec.body(f"{side}_elbow_link").add_site(name=f"{side}_hand", pos=pos, size=[0.003])
  # 躯干实体碰撞 + 终止条件共同防止「钻到地下刷分」。
  spec.body("base_link").add_geom(
    name="crawl_torso_collision",
    type=mujoco.mjtGeom.mjGEOM_BOX,
    pos=list(TORSO_BOX_POS),
    size=list(TORSO_BOX_HALF_SIZE),
    mass=0,
    group=3,
  )
  return spec


def robot_cfg() -> EntityCfg:
  return EntityCfg(
    spec_fn=crawl_spec,
    init_state=EntityCfg.InitialStateCfg(
      pos=(0, 0, RESET_HEIGHT),
      rot=(math.cos(PITCH / 2), 0, math.sin(PITCH / 2), 0),
      joint_pos=JOINT_POSE,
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


__all__ = [
  "FOOT_GEOMS",
  "HEIGHT",
  "HAND_RADIUS",
  "JOINT_POSE",
  "PITCH",
  "RESET_HEIGHT",
  "SUPPORT_GEOMS",
  "SUPPORT_SITES",
  "crawl_spec",
  "robot_cfg",
]
