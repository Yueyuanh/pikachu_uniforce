"""RSL-RL configuration."""

from dataclasses import dataclass, field
from typing import Any, Literal, Tuple


@dataclass
class RslRlModelCfg:
  """Config for a single neural network model (Actor or Critic)."""

  hidden_dims: Tuple[int, ...] = (128, 128, 128)
  """The hidden dimensions of the network."""
  activation: str = "elu"
  """The activation function."""
  obs_normalization: bool = False
  """Whether to normalize the observations. Default is False."""
  cnn_cfg: dict[str, Any] | None = None
  """CNN encoder config. When set, class_name should be "CNNModel".

  Passed to ``rsl_rl.modules.CNN``. Common keys: output_channels,
  kernel_size, stride, padding, activation, global_pool, max_pool.
  """
  distribution_cfg: dict[str, Any] | None = None
  """Distribution config dict passed to rsl_rl. Example::

    {"class_name": "GaussianDistribution",
     "init_std": 1.0, "std_type": "scalar"}

  ``None`` means deterministic output (use for critic).
  """
  rnn_type: str | None = None
  """RNN type ("lstm" or "gru"). When set, class_name should be "RNNModel"."""
  rnn_hidden_dim: int = 256
  """Hidden state dimension for the RNN."""
  rnn_num_layers: int = 1
  """Number of stacked RNN layers."""
  class_name: str = "MLPModel"
  """Model class name resolved by RSL-RL (MLPModel, CNNModel, or RNNModel)."""


@dataclass
class RslRlPpoAlgorithmCfg:
  """Config for the PPO algorithm."""

  num_learning_epochs: int = 5
  """The number of learning epochs per update."""
  num_mini_batches: int = 4
  """The number of mini-batches per update.
  mini batch size = num_envs * num_steps / num_mini_batches
  """
  learning_rate: float = 1e-3
  """The learning rate."""
  schedule: Literal["adaptive", "fixed"] = "adaptive"
  """The learning rate schedule."""
  gamma: float = 0.99
  """The discount factor."""
  lam: float = 0.95
  """The lambda parameter for Generalized Advantage Estimation (GAE)."""
  entropy_coef: float = 0.005
  """The coefficient for the entropy loss."""
  desired_kl: float = 0.01
  """The desired KL divergence between the new and old policies."""
  max_grad_norm: float = 1.0
  """The maximum gradient norm for the policy."""
  value_loss_coef: float = 1.0
  """The coefficient for the value loss."""
  use_clipped_value_loss: bool = True
  """Whether to use clipped value loss."""
  clip_param: float = 0.2
  """The clipping parameter for the policy."""
  normalize_advantage_per_mini_batch: bool = False
  """Whether to normalize the advantage per mini-batch. Default is False. If True, the
  advantage is normalized over the mini-batches only. Otherwise, the advantage is
  normalized over the entire collected trajectories.
  """
  optimizer: Literal["adam", "adamw", "sgd", "rmsprop"] = "adam"
  """The optimizer to use."""
  share_cnn_encoders: bool = False
  """Share CNN encoders between actor and critic."""
  symmetry_cfg: dict[str, Any] | None = None
  """rsl_rl symmetry extension config (``rsl_rl.extensions.Symmetry``).

  Keys: ``data_augmentation_func`` (callable or ``"module:attr"`` path),
  ``use_data_augmentation``, ``use_mirror_loss``, ``mirror_loss_coeff``.
  ``None`` (default) disables the extension entirely. The runner injects the
  live env object under ``env`` at construction time.
  """
  class_name: str = "PPO"
  """Algorithm class name resolved by RSL-RL."""


@dataclass
class RslRlDaggerPpoAlgorithmCfg(RslRlPpoAlgorithmCfg):
  """Config for the DAgger + PPO hybrid algorithm (PHP distillation).

  ``L = λ_PPO · L_PPO + λ_D · L_BC``,λ_D 线性退火但**永不为 0**。
  """

  class_name: str = "mjlab.rl.dagger_ppo:DaggerPPO"
  """Algorithm class name resolved by RSL-RL."""
  lambda_d_start: float = 1.0
  """BC 项的初始权重。"""
  lambda_d_final: float = 0.1
  """BC 项的退火终点权重(PHP:BC 全程保留,不归零)。"""
  lambda_d_anneal_iters: int = 5000
  """λ_D 从 start 线性退火到 final 所经历的迭代数。"""
  bc_loss_type: Literal["mse", "huber"] = "mse"
  """BC 损失类型。"""
  bc_mask_terminations: bool = True
  """是否把"学生真终止(非超时)"样本的 BC 权重置 0(PHP Module 3)。"""


@dataclass
class RslRlBaseRunnerCfg:
  seed: int = 42
  """The seed for the experiment. Default is 42."""
  num_steps_per_env: int = 24
  """The number of steps per environment update."""
  max_iterations: int = 300
  """The maximum number of iterations."""
  obs_groups: dict[str, tuple[str, ...]] = field(
    default_factory=lambda: {"actor": ("actor",), "critic": ("critic",)},
  )
  save_interval: int = 50
  """The number of iterations between saves."""
  experiment_name: str = "exp1"
  """Directory name used to group runs under ``{log_root}/{experiment_name}/``.
  The log root defaults to ``logs/rsl_rl`` and can be overridden with
  ``--log-root`` on the CLI."""
  run_name: str = ""
  """Optional label appended to the timestamped run directory
  (e.g. ``2025-01-27_14-30-00_{run_name}``). Also becomes the
  display name for the run in wandb."""
  logger: Literal["wandb", "tensorboard"] = "wandb"
  """The logger to use. Default is wandb."""
  wandb_project: str = "mjlab"
  """The wandb project name."""
  wandb_tags: Tuple[str, ...] = ()
  """Tags for the wandb run. Default is empty tuple."""
  resume: bool = False
  """Whether to resume the experiment. Default is False."""
  load_run: str | None = ".*"
  """The run directory to load. Default is ".*" which means all runs. If regex
  expression, the latest (alphabetical order) matching run will be loaded.
  """
  load_checkpoint: str | None = "model_.*.pt"
  """The checkpoint file to load. Default is "model_.*.pt" (all). If regex expression,
  the latest (alphabetical order) matching file will be loaded.
  """
  clip_actions: float | None = None
  """The clipping range for action values. If None (default), no clipping is applied."""
  upload_model: bool = True
  """Whether to upload model files (.pt, .onnx) to W&B on save. Set to
  False to keep metric logging but avoid storage usage. Default is True."""
  export_onnx: bool = True
  """Whether to write an ``.onnx`` next to every checkpoint on save.

  Set to False for long training runs that are evaluated in-process: exporting
  costs a few hundred ms per save and leaves one ~0.8 MB file per checkpoint,
  which is pure overhead when no deployment build reads them. Default is True
  to preserve the existing behaviour of the other task families."""


@dataclass
class RslRlOnPolicyRunnerCfg(RslRlBaseRunnerCfg):
  class_name: str = "OnPolicyRunner"
  """The runner class name. Default is OnPolicyRunner."""
  actor: RslRlModelCfg = field(
    default_factory=lambda: RslRlModelCfg(
      distribution_cfg={
        "class_name": "GaussianDistribution",
        "init_std": 1.0,
        "std_type": "scalar",
      }
    )
  )
  """The actor configuration."""
  critic: RslRlModelCfg = field(default_factory=RslRlModelCfg)
  """The critic configuration."""
  algorithm: RslRlPpoAlgorithmCfg = field(default_factory=RslRlPpoAlgorithmCfg)
  """The algorithm configuration."""


@dataclass
class RslRlDaggerRunnerCfg(RslRlOnPolicyRunnerCfg):
  """Runner config for DAgger + PPO distillation from a frozen teacher.

  比 ``RslRlOnPolicyRunnerCfg`` 多一个 ``teacher`` 网络与 ``teacher_checkpoint``
  (教师权重路径)。教师与学生共用同一个 env:env 的 ``teacher`` 观测组必须与
  教师训练时的 ``actor`` 观测组**逐项同构**,否则权重加载会形状不匹配。
  """

  class_name: str = "mjlab.rl.dagger_runner:DaggerOnPolicyRunner"
  """The runner class name."""
  teacher: RslRlModelCfg = field(
    default_factory=lambda: RslRlModelCfg(
      hidden_dims=(512, 256, 128),
      activation="elu",
      obs_normalization=True,
      distribution_cfg={
        "class_name": "GaussianDistribution",
        "init_std": 1.0,
        "std_type": "scalar",
      },
    )
  )
  """冻结的教师网络配置(须与教师训练时一致)。"""
  teacher_checkpoint: str = ""
  """教师 checkpoint(``model_*.pt``)路径。空字符串 = 跳过加载。"""
  algorithm: RslRlDaggerPpoAlgorithmCfg = field(
    default_factory=RslRlDaggerPpoAlgorithmCfg
  )
  """The algorithm configuration."""
