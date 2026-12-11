"""Independent V038 PPO recipes warm-started from pinned V0375 actors."""

from dataclasses import dataclass, fields
from pathlib import Path

from mjlab.rl import RslRlOnPolicyRunnerCfg

_ROOT = Path(__file__).resolve().parents[6]
V0375_BIPED = _ROOT / (
  "pre_train/rsl_rl/pikachu_v0375/velocity-flat/"
  "biped-v037-source-e03-23dof/E03-R01-26-11-17/model_4997.pt"
)
V0375_BIPED_SHA = "50bb351621b9fbcd4ad603db9615700070177c9392d30c046d7fda88abc3a397"
V0375_CRAWL = _ROOT / (
  "pre_train/rsl_rl/pikachu_v0375/velocity-flat/"
  "crawl-yaw-window-reverse-sym-e04-23dof/E04-R01-26-11-25/model_2999.pt"
)
V0375_CRAWL_SHA = "b4e02a89c867b067491768d5fa16a20ccda957fd7f538ba3cd857fb2274b91ca"


@dataclass
class V038TransferRunnerCfg(RslRlOnPolicyRunnerCfg):
  source_checkpoint: str = ""
  source_sha256: str = ""


def _base_ppo_cfg(mode: str) -> RslRlOnPolicyRunnerCfg:
  cfg = RslRlOnPolicyRunnerCfg()
  cfg.seed = 42
  cfg.num_steps_per_env = 24
  cfg.max_iterations = 6000
  cfg.save_interval = 500
  cfg.actor.hidden_dims = (512, 256, 128)
  cfg.actor.activation = "elu"
  cfg.actor.obs_normalization = True
  cfg.actor.distribution_cfg = {
    "class_name": "GaussianDistribution",
    "init_std": 1.0 if mode == "biped" else 0.5,
    "std_type": "scalar",
  }
  cfg.critic.hidden_dims = (512, 256, 128)
  cfg.critic.activation = "elu"
  cfg.critic.obs_normalization = True
  cfg.critic.distribution_cfg = None
  cfg.algorithm.num_learning_epochs = 5
  cfg.algorithm.num_mini_batches = 4
  cfg.algorithm.learning_rate = 1.0e-4 if mode == "biped" else 3.0e-5
  cfg.algorithm.schedule = "adaptive"
  cfg.algorithm.gamma = 0.99
  cfg.algorithm.lam = 0.95
  cfg.algorithm.entropy_coef = 5.0e-4 if mode == "biped" else 5.0e-3
  cfg.algorithm.desired_kl = 0.01
  cfg.algorithm.max_grad_norm = 1.0
  cfg.algorithm.value_loss_coef = 1.0
  cfg.algorithm.use_clipped_value_loss = True
  cfg.algorithm.clip_param = 0.2
  cfg.algorithm.normalize_advantage_per_mini_batch = False
  cfg.algorithm.optimizer = "adam"
  cfg.algorithm.share_cnn_encoders = False
  cfg.algorithm.symmetry_cfg = {
    "data_augmentation_func": "mjlab.tasks.velocity.config.pikachu_v038.symmetry:pikachu_v038_data_augmentation",
    "use_data_augmentation": True,
    "use_mirror_loss": True,
    "mirror_loss_coeff": 0.05,
  }
  cfg.logger = "tensorboard"
  cfg.upload_model = False
  cfg.export_onnx = False
  cfg.resume = False
  cfg.load_run = None
  cfg.load_checkpoint = None
  return cfg


def _transfer_cfg(mode: str, source: Path, sha: str) -> V038TransferRunnerCfg:
  base = _base_ppo_cfg(mode)
  return V038TransferRunnerCfg(
    **{field.name: getattr(base, field.name) for field in fields(base)},
    source_checkpoint=str(source),
    source_sha256=sha,
  )


def v038_biped_ppo_cfg():
  cfg = _transfer_cfg("biped", V0375_BIPED, V0375_BIPED_SHA)
  assert cfg.algorithm.symmetry_cfg is not None
  cfg.algorithm.symmetry_cfg["data_augmentation_func"] = (
    "mjlab.tasks.velocity.config.pikachu_v038.symmetry:pikachu_v038_data_augmentation"
  )
  cfg.max_iterations = 6000
  cfg.save_interval = 500
  cfg.experiment_name = "pikachu_v038/velocity-flat/biped-low-speed-e03-23dof"
  cfg.wandb_project = "pikachu-v038-velocity-biped-low-speed"
  cfg.wandb_tags = (
    "v038",
    "biped",
    "v0375-actor-transfer",
    "low-speed-0.03-0.20",
    "low-speed-progress-deficit",
    "consistent-standing-gates",
    "23-dof",
  )
  return cfg


def v038_crawl_ppo_cfg():
  cfg = _transfer_cfg("crawl", V0375_CRAWL, V0375_CRAWL_SHA)
  cfg.algorithm.symmetry_cfg = {
    "data_augmentation_func": (
      "mjlab.tasks.velocity.config.pikachu_v038.symmetry:pikachu_v038_data_augmentation"
    ),
    "use_data_augmentation": True,
    "use_mirror_loss": True,
    "mirror_loss_coeff": 0.05,
  }
  cfg.max_iterations = 6000
  cfg.save_interval = 500
  cfg.experiment_name = "pikachu_v038/velocity-flat/crawl-collision-e01-23dof"
  cfg.wandb_project = "pikachu-v038-velocity-crawl-collision"
  cfg.wandb_tags = (
    "v038",
    "crawl",
    "v0375-actor-transfer",
    "arm-leg-collision",
    "23-dof",
  )
  return cfg


def v038_scratch_ppo_cfg(mode: str) -> RslRlOnPolicyRunnerCfg:
  if mode not in ("biped", "crawl"):
    raise ValueError(f"unknown V038 velocity mode: {mode}")
  transfer = v038_biped_ppo_cfg() if mode == "biped" else v038_crawl_ppo_cfg()
  cfg = RslRlOnPolicyRunnerCfg(
    **{
      field.name: getattr(transfer, field.name)
      for field in fields(RslRlOnPolicyRunnerCfg)
    }
  )
  cfg.experiment_name = f"pikachu_v038/velocity-flat/{mode}-scratch-e01-23dof"
  cfg.wandb_project = f"pikachu-v038-velocity-{mode}-scratch"
  cfg.wandb_tags = ("v038", mode, "from-scratch", "23-dof")
  return cfg
