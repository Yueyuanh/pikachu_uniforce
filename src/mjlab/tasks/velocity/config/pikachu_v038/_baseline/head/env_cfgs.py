"""pikachu_v038 本地训练组件：env_cfgs。"""

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.envs.mdp.actions import JointPositionActionCfg
from mjlab.managers.curriculum_manager import CurriculumTermCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.tasks.pikachu_foot_telemetry import add_pikachu_foot_telemetry_metrics
from mjlab.tasks.pikachu_metrics import add_pikachu_telemetry_metrics
from mjlab.tasks.velocity import mdp as velocity_mdp
from mjlab.tasks.velocity.config.pikachu_v038._baseline.biped.env_cfgs import (
  ARM_JOINTS,
  pikachu_v035_biped_env_cfg,
  pikachu_v035_biped_straight_env_cfg,
  pikachu_v035_biped_t6_env_cfg,
)
from mjlab.tasks.velocity.config.pikachu_v038._baseline.crawl import mdp as crawl_mdp
from mjlab.tasks.velocity.config.pikachu_v038._baseline.crawl.env_cfgs import (
  crawl_env_cfg,
)
from mjlab.tasks.velocity.config.pikachu_v038._baseline.head.assets import (
  ACTUATOR_GROUPS,
  POLICY_OBSERVATION_JOINT_NAMES,
)
from mjlab.tasks.velocity.mdp import UniformVelocityCommandCfg

from . import mdp
from .robot import CRAWL_HEAD_TARGET, HEAD_JOINTS, biped_robot_cfg, crawl_robot_cfg

CRAWL_PHASE_SYMMETRY_JOINTS = tuple(
  f"{side}_{kind}_joint"
  for kind in (
    "hip_pitch",
    "hip_roll",
    "hip_yaw",
    "knee",
    "ankle",
    "arm_pitch",
    "arm_roll",
    "arm_yaw",
    "elbow",
  )
  for side in ("left", "right")
)

# The original V036 shoulder axes have the opposite sign from V035.  Keep the
# same physical arm window while expressing it in V036 joint coordinates.
V036_ARM_BOUNDS_DEGREES = (
  (-10.0, 10.0),
  (45.0, 53.0),
  (-5.0, 5.0),
  (0.0, 10.0),
  (-10.0, 10.0),
  (-53.0, -45.0),
  (-5.0, 5.0),
  (-10.0, 0.0),
)


def _configure_head_action(cfg: ManagerBasedRlEnvCfg) -> None:
  action = cfg.actions["joint_pos"]
  assert isinstance(action, JointPositionActionCfg)
  assert isinstance(action.scale, dict)
  action.scale[r"head_.*_joint"] = 0.25


def _configure_v036_telemetry(cfg: ManagerBasedRlEnvCfg) -> None:
  """Replace the inherited V035 joint set with all 21 V036 joints."""
  add_pikachu_telemetry_metrics(
    cfg,
    joint_names=POLICY_OBSERVATION_JOINT_NAMES,
    actuator_groups=ACTUATOR_GROUPS,
  )
  if any(name.startswith("foot_") for name in cfg.metrics):
    add_pikachu_foot_telemetry_metrics(
      cfg, joint_names=POLICY_OBSERVATION_JOINT_NAMES, entity_name="robot"
    )
  # Crawl's contact sensor has [left hand, right hand, left foot, right foot],
  # while these shared metrics select only the two rear foot sites.
  if "support_count" in cfg.metrics:
    cfg.metrics[
      "foot_slip_velocity_m_s"
    ].func = crawl_mdp.rear_foot_contact_speed_metric
    cfg.metrics["foot_slip_velocity_m_s"].params = {}
    cfg.metrics["foot_slide_fraction"].func = crawl_mdp.rear_foot_contact_speed_metric
    cfg.metrics["foot_slide_fraction"].params = {"threshold": 0.2}


def _configure_v036_biped(cfg: ManagerBasedRlEnvCfg) -> ManagerBasedRlEnvCfg:
  cfg.scene.entities = {"robot": biped_robot_cfg()}
  _configure_head_action(cfg)
  _configure_v036_telemetry(cfg)
  head = SceneEntityCfg("robot", joint_names=HEAD_JOINTS, preserve_order=True)
  cfg.rewards["head_upright"] = RewardTermCfg(
    func=velocity_mdp.upright,
    weight=1.5,
    params={
      "std": 0.12,
      "asset_cfg": SceneEntityCfg("robot", body_names=("head_yaw_link",)),
    },
  )
  cfg.rewards["head_center"] = RewardTermCfg(
    func=mdp.head_joint_target_l2,
    weight=-0.20,
    params={"asset_cfg": head, "target": (0.0, 0.0, 0.0)},
  )
  cfg.rewards["head_velocity"] = RewardTermCfg(
    func=mdp.head_joint_velocity_l2,
    weight=-0.01,
    params={"asset_cfg": head},
  )
  return cfg


def pikachu_v036_biped_base_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  """E0: learn basic locomotion from random initialization."""
  return _configure_v036_biped(pikachu_v035_biped_t6_env_cfg(play=play))


def pikachu_v036_biped_intermediate_env_cfg(
  play: bool = False,
) -> ManagerBasedRlEnvCfg:
  """E1: refine a V036 E0 policy with standing and arm-clearance terms."""
  cfg = _configure_v036_biped(pikachu_v035_biped_env_cfg(play=play))
  cfg.rewards["arm_position_window"].params.update(
    asset_cfg=SceneEntityCfg("robot", joint_names=ARM_JOINTS, preserve_order=True),
    bounds_degrees=V036_ARM_BOUNDS_DEGREES,
  )
  return cfg


def pikachu_v036_biped_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  """E2: final straight-walking and upright-head refinement."""
  cfg = _configure_v036_biped(pikachu_v035_biped_straight_env_cfg(play=play))
  cfg.rewards["arm_position_window"].params.update(
    asset_cfg=SceneEntityCfg("robot", joint_names=ARM_JOINTS, preserve_order=True),
    bounds_degrees=V036_ARM_BOUNDS_DEGREES,
  )
  return cfg


def pikachu_v036_crawl_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  cfg = crawl_env_cfg(play=play)
  cfg.scene.entities = {"robot": crawl_robot_cfg()}
  _configure_head_action(cfg)
  _configure_v036_telemetry(cfg)
  head = SceneEntityCfg("robot", joint_names=HEAD_JOINTS, preserve_order=True)
  cfg.rewards["head_look_up"] = RewardTermCfg(
    func=mdp.head_joint_target_l2,
    weight=-3.0,
    params={"asset_cfg": head, "target": CRAWL_HEAD_TARGET},
  )
  cfg.rewards["head_velocity"] = RewardTermCfg(
    func=mdp.head_joint_velocity_l2,
    weight=-0.01,
    params={"asset_cfg": head},
  )
  cfg.rewards["phase_joint_symmetry"] = RewardTermCfg(
    func=mdp.phase_joint_symmetry_l2,
    weight=-0.50,
    params={
      "asset_cfg": SceneEntityCfg(
        "robot", joint_names=CRAWL_PHASE_SYMMETRY_JOINTS, preserve_order=True
      ),
      "position_scale": 0.35,
      "velocity_scale": 4.0,
    },
  )
  return cfg


def pikachu_v036_crawl_base_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  """Cold-start crawl curriculum before the promoted fine-tuning reward stack."""
  cfg = pikachu_v036_crawl_env_cfg(play=play)
  if not play:
    cfg.scene.num_envs = 1024
  command = cfg.commands["twist"]
  assert isinstance(command, UniformVelocityCommandCfg)
  command.rel_forward_envs = 0.0
  command.rel_backward_envs = 0.0
  command.rel_lateral_envs = 0.0
  command.rel_standing_envs = 0.10
  command.ranges.lin_vel_x = (0.08, 0.20)
  command.ranges.lin_vel_y = (0.0, 0.0)
  command.ranges.ang_vel_z = (0.0, 0.0)
  if not play:
    cfg.curriculum = {
      "command_vel": CurriculumTermCfg(
        func=velocity_mdp.commands_vel,
        params={
          "command_name": "twist",
          "velocity_stages": [
            {
              "step": 0,
              "lin_vel_x": (0.08, 0.20),
              "lin_vel_y": (0.0, 0.0),
              "ang_vel_z": (0.0, 0.0),
            },
            {
              "step": 1000 * 24,
              "lin_vel_x": (-0.10, 0.25),
              "lin_vel_y": (-0.08, 0.08),
              "ang_vel_z": (-0.20, 0.20),
            },
          ],
        },
      )
    }

  base_rewards = {
    "track_linear_velocity",
    "linear_velocity_huber",
    "track_angular_velocity",
    "crawl_orientation",
    "crawl_height",
    "crawl_pose",
    "support",
    "gait_contacts",
    "swing_height",
    "swing_air_time",
    "support_slip",
    "action_rate_l2",
    "dof_pos_limits",
    "vertical_velocity",
    "head_look_up",
    "head_velocity",
    "phase_joint_symmetry",
  }
  cfg.rewards = {
    name: reward for name, reward in cfg.rewards.items() if name in base_rewards
  }
  cfg.rewards["crawl_height"].weight = -0.3
  cfg.rewards["gait_contacts"].weight = 1.5
  cfg.rewards["swing_height"].weight = -0.5
  cfg.rewards["action_rate_l2"].weight = -0.05
  cfg.rewards["phase_joint_symmetry"].weight = -0.20
  return cfg


#: 全向爬行的四档命令范围 ``(lin_vel_x, lin_vel_y, ang_vel_z)``。
#: 第 0 档与 E09 验证过的纯前进冷启动一致；后退收在 −0.15，因为 E09 外推显示
#: 爬行过 −0.10 就跟不动（−0.30 只有 21%），前进则能到 +0.50（92%）。
CRAWL_OMNI_RANGES = (
  ((0.10, 0.25), (0.0, 0.0), (0.0, 0.0)),
  ((-0.10, 0.30), (-0.05, 0.05), (-0.10, 0.10)),
  ((-0.15, 0.40), (-0.08, 0.08), (-0.15, 0.15)),
  ((-0.15, 0.50), (-0.08, 0.08), (-0.20, 0.20)),
)
# More zero-command rollouts teach a deliberate return to the reset posture.
CRAWL_OMNI_STANDING_FRACTION = 0.20
#: 各档留 20% 站立 env，**不开方向桶**。
#:
#: 桶给纯方向 env 做钳位（前进取 ``[min(0.3, max), max]``），只有范围上限明显
#: 大于 0.3 时才有"由易到难"的台阶。E10-R01 在第 0 档就开桶，前进被钉成恒
#: 0.25、横向只剩 ±0.04（站桩即可拿 90% 跟踪分）→ 收敛到站着不动；E10-R02
#: 把桶推到第 1 档（上限 0.30）后 reward 从 37 一路掉到 2.8。横向桶同理，范围
#: 只有 ±0.08 时会被钳成恒 ±0.08。方向覆盖改用 E09 验证过的均匀采样完成。
CRAWL_OMNI_STAGE_STEPS = (0, 800 * 24, 1600 * 24, 2400 * 24)
CRAWL_OMNI_VELOCITY_STAGES = tuple(
  {
    "step": step,
    "lin_vel_x": ranges[0],
    "lin_vel_y": ranges[1],
    "ang_vel_z": ranges[2],
    "rel_standing_envs": CRAWL_OMNI_STANDING_FRACTION,
  }
  for step, ranges in zip(CRAWL_OMNI_STAGE_STEPS, CRAWL_OMNI_RANGES, strict=True)
)


def pikachu_v036_crawl_omni_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  """E11: 全向 crawl，收紧后足放平并训练零速回到默认姿态。

  延续 E10 的四档课程与奖励，只调整足底死区并加强站立姿态保持：
  1. 足底倾角 tolerance 15° → 8°，继续使用已验证不压步态的 −0.40 权重；
  2. 零速命令占比提高到 20%，并显式惩罚关节偏离 reset 姿态与残余关节速度。

  E10 相对 ``pikachu_v036_crawl_base_env_cfg``（E09）的既有差异：
  1. 命令课程四档，逐档放宽范围：第 0 档纯前进（0.10–0.25，与 E09 一致），
     第 1 档起加入反向/横向/转向，第 3 档到 −0.15…+0.50；全程不开方向桶，
     理由见 ``CRAWL_OMNI_VELOCITY_STAGES``；
  2. ``track_linear_velocity`` 的 std 0.08 → 0.10，避免 0.5 m/s 档奖励饱和；
  3. 新增 ``foot_flat`` / ``sole_area_symmetry``（修"一只脚脚尖点地"），
     ``phase_joint_symmetry`` 保持 E09 的 −0.20。
  """
  cfg = pikachu_v036_crawl_base_env_cfg(play=play)
  command = cfg.commands["twist"]
  assert isinstance(command, UniformVelocityCommandCfg)
  # play 用最终档（评估要覆盖全范围），训练从第 0 档起步再靠课程推进。
  ranges = CRAWL_OMNI_RANGES[-1] if play else CRAWL_OMNI_RANGES[0]
  command.ranges.lin_vel_x = ranges[0]
  command.ranges.lin_vel_y = ranges[1]
  command.ranges.ang_vel_z = ranges[2]
  command.rel_forward_envs = 0.0
  command.rel_backward_envs = 0.0
  command.rel_lateral_envs = 0.0
  command.rel_standing_envs = CRAWL_OMNI_STANDING_FRACTION
  if not play:
    cfg.curriculum = {
      "command_vel": CurriculumTermCfg(
        func=velocity_mdp.commands_vel,
        params={
          "command_name": "twist",
          "velocity_stages": list(CRAWL_OMNI_VELOCITY_STAGES),
        },
      )
    }

  cfg.rewards["track_linear_velocity"].params = {"lin_std": 0.10}
  cfg.rewards["phase_joint_symmetry"].weight = -0.20
  cfg.rewards["elbow_bilateral_symmetry"] = RewardTermCfg(
    func=mdp.elbow_bilateral_symmetry_l2,
    weight=-1.0,
    params={
      "asset_cfg": SceneEntityCfg(
        "robot",
        joint_names=("left_elbow_joint", "right_elbow_joint"),
        preserve_order=True,
      ),
      "position_scale": 0.25,
      "velocity_scale": 4.0,
      "command_threshold": 0.04,
    },
  )
  # 权重按"在真实步态上的期望值"定，不能拍脑袋：E09 策略实测鞋底倾角
  # 左 11.3°/右 17.7°、接触 taxel 5.6 与 2.4/25、左右差 21%，对应
  # foot_flat 原始值 0.03、sole_area_symmetry 原始值 0.66。跟踪奖励每步
  # 上限才 1.0，所以这两项必须小一个量级：−1.0/−1.0 会让"四脚贴地平均
  # 受力"比走路更划算（E10-R02 的拖行）。−0.40/−0.20 经 150 iter 冷启动
  # 对照验证不压步态（air_time 0.056 s，无足底项为 0.057 s）。
  cfg.rewards["foot_flat"] = RewardTermCfg(
    func=mdp.foot_flat,
    weight=-0.40,
    params={"entity_name": "robot", "tolerance_deg": 8.0, "scale_deg": 15.0},
  )
  cfg.rewards["sole_area_symmetry"] = RewardTermCfg(
    func=mdp.sole_area_symmetry,
    weight=-0.20,
    params={"entity_name": "robot", "tolerance": 0.05, "scale": 0.20},
  )
  cfg.rewards["zero_command_hold"] = RewardTermCfg(
    func=mdp.zero_command_hold,
    weight=-0.50,
    params={
      "asset_cfg": SceneEntityCfg(
        "robot", joint_names=POLICY_OBSERVATION_JOINT_NAMES, preserve_order=True
      ),
      "command_name": "twist",
      "command_threshold": 0.04,
      "position_scale": 0.35,
      "velocity_scale": 1.5,
    },
  )
  return cfg
