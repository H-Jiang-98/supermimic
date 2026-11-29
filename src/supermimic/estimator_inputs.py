"""Versioned, differentiable inputs for the estimator-in-the-loop actor.

This module deliberately depends only on PyTorch. A caller supplies a current
state (or posterior) and an already aligned reference window; no simulator state
is looked up here. Rotations are matrices, linear velocities are world-frame,
and covariance coordinates are right-local ``[theta, rho, nu]``.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field, fields
from functools import lru_cache
from typing import Any, Literal, Protocol

import torch

from supermimic.eit_methods import (
  METHODS,
  POLICY_VERSIONS,
  EstimatorGroup,
  PolicyVersion,
)
from supermimic.local_control import (
  GOAL_DIM,
  LocalReference,
  privileged_goal,
  root_tracking_covariance,
  root_tracking_error,
)
from supermimic.utils.lie_state import LieState, boxplus
from supermimic.utils.validation import (
  check_covariance,
  rotation_valid,
  validate_rotation,
)

V8_INPUT_VERSION = "eit_tracking_history_v8"
TRACKING_COVARIANCE_ENCODING = "root_tracking9_log_std_corr_v1"


@dataclass(frozen=True)
class GaussianMeasurementConfig:
  """Sensor noise with default +/-3 sigma matching the legacy uniform bounds.

  Known actions are never corrupted; Gaussian samples are not clipped.
  """

  gravity_std: float = 0.05 / 3.0
  angular_velocity_std: float = 0.2 / 3.0
  joint_position_std: float = 0.01 / 3.0
  joint_velocity_std: float = 0.5 / 3.0

  def __post_init__(self) -> None:
    for name, value in asdict(self).items():
      if not math.isfinite(value) or value <= 0:
        raise ValueError(f"Measurement {name} must be finite and strictly positive")

  @classmethod
  def from_dict(cls, values: object) -> GaussianMeasurementConfig:
    if not isinstance(values, dict) or values.keys() != {
      item.name for item in fields(cls)
    }:
      raise ValueError("Checkpoint measurement noise configuration is incomplete")
    return cls(**values)

  def _tensors(self, num_joints: int, *, device=None, dtype=None):
    if num_joints <= 0:
      raise ValueError("num_joints must be positive")
    # Resolve implicit devices before caching, including the current CUDA index.
    if (
      dtype is None
      or not isinstance(device, torch.device)
      or (device.type != "cpu" and device.index is None)
    ):
      reference = torch.empty(0, device=device, dtype=dtype)
      device, dtype = reference.device, reference.dtype
    return _measurement_tensors(self, num_joints, device, dtype)

  def standard_deviations(
    self, num_joints: int, *, device=None, dtype=None
  ) -> torch.Tensor:
    return self._tensors(num_joints, device=device, dtype=dtype)[0].clone()

  def covariance(self, num_joints: int, *, device=None, dtype=None) -> torch.Tensor:
    """The exact observation covariance V, excluding previous actions."""
    return torch.diag(self._tensors(num_joints, device=device, dtype=dtype)[1])


@lru_cache(maxsize=32)
@torch.inference_mode(False)
def _measurement_tensors(
  config: GaussianMeasurementConfig,
  num_joints: int,
  device: torch.device,
  dtype: torch.dtype,
) -> tuple[torch.Tensor, torch.Tensor]:
  """Private constants shared by collection and autograd-enabled imagination."""
  if not dtype.is_floating_point:
    raise ValueError("Measurement standard deviations require a floating-point dtype")
  # Cached constants must outlive every torch.func transform that requests them.
  # Disabling inference mode alone still creates transform-wrapped tensors.
  with torch._C._DisableFuncTorch():
    std = torch.tensor(
      [config.gravity_std] * 3
      + [config.angular_velocity_std] * 3
      + [config.joint_position_std] * num_joints
      + [config.joint_velocity_std] * num_joints,
      device=device,
      dtype=dtype,
    )
    variance = std.square()
    valid = variance.isfinite() & (variance > 0)
    if not valid.all():
      group_valid = valid[[0, 3, 6, 6 + num_joints]].tolist()
      name = fields(config)[group_valid.index(False)].name
      raise ValueError(
        f"Measurement {name} variance must be finite and positive in {dtype}"
      )
  return std, variance


@dataclass(frozen=True)
class EITInputConfig:
  group: EstimatorGroup = "mean"
  mode: Literal["train", "eval"] = "train"
  history_length: int = 5
  residual_actor: bool = False
  version: str = V8_INPUT_VERSION
  covariance_encoding: str = TRACKING_COVARIANCE_ENCODING
  covariance_std_floor: float = 1e-6
  covariance_scales: tuple[float, float, float] = (1.0, 1.0, 1.0)
  measurement_noise: GaussianMeasurementConfig = field(
    default_factory=GaussianMeasurementConfig
  )
  policy_version: PolicyVersion = "v9"
  gt_pose_std: tuple[float, float] = (0.03, 0.03)
  gt_velocity_std: float = 0.2

  def __post_init__(self) -> None:
    if self.policy_version not in POLICY_VERSIONS:
      raise ValueError("Unsupported EIT policy version")
    if self.group not in METHODS:
      raise ValueError("EIT tracking requires gt, mean or belief")
    if type(self.history_length) is not int or self.history_length != 5:
      raise ValueError("EIT tracking requires five complete history frames")
    if len(self.gt_pose_std) != 2 or any(
      not math.isfinite(value) or value < 0
      for value in (*self.gt_pose_std, self.gt_velocity_std)
    ):
      raise ValueError("GT noise requires finite nonnegative standard deviations")
    if type(self.residual_actor) is not bool:
      raise ValueError("residual_actor must be a boolean")
    if self.mode not in ("train", "eval"):
      raise ValueError(f"Unknown actor input mode: {self.mode}")
    if (
      self.version != V8_INPUT_VERSION
      or self.covariance_encoding != TRACKING_COVARIANCE_ENCODING
    ):
      raise ValueError("Unsupported estimator actor input/covariance version")
    if not math.isfinite(self.covariance_std_floor) or self.covariance_std_floor <= 0:
      raise ValueError("covariance_std_floor must be finite and positive")
    if len(self.covariance_scales) != 3 or any(
      not math.isfinite(x) or x <= 0 for x in self.covariance_scales
    ):
      raise ValueError(
        "covariance_scales must contain positive rotation/position/velocity scales"
      )
    if not isinstance(self.measurement_noise, GaussianMeasurementConfig):
      raise TypeError("measurement_noise must be GaussianMeasurementConfig")

  @property
  def actor_frame_dim(self) -> int:
    return 102

  @property
  def observation_layout(self) -> dict:
    return {
      "history_length": self.history_length,
      "frame_dim": self.actor_frame_dim,
      "order": "oldest_first",
      "fields": [
        ("proprio", 64),
        ("previous_executed_action", 29),
        ("se3_log_state_inverse_reference", 6),
        ("reference_velocity_in_state_body_minus_body_velocity", 3),
      ],
    }

  @property
  def unfiltered_policy(self) -> bool:
    return not self.uses_posterior

  @property
  def goal_dim(self) -> int:
    return GOAL_DIM

  @property
  def uses_posterior(self) -> bool:
    return self.group != "gt" or self.mode == "eval"

  @property
  def uses_uncertainty(self) -> bool:
    return self.group == "belief"

  @property
  def critic_uses_belief(self) -> bool:
    return self.group != "gt"

  def to_dict(self) -> dict[str, Any]:
    return asdict(self)

  @classmethod
  def from_dict(cls, values: dict[str, Any]) -> EITInputConfig:
    values = dict(values)
    if values.get("policy_version") not in POLICY_VERSIONS:
      raise ValueError("Checkpoint requires an explicit v8 or v9 policy version")
    if (
      values.get("version") != V8_INPUT_VERSION
      or values.get("covariance_encoding") != TRACKING_COVARIANCE_ENCODING
    ):
      raise ValueError("Unsupported estimator actor input/covariance version")
    missing = {item.name for item in fields(cls)} - values.keys()
    if missing:
      raise ValueError(
        f"Checkpoint lacks estimator input configuration: {sorted(missing)}"
      )
    if isinstance(values.get("measurement_noise"), dict):
      values["measurement_noise"] = GaussianMeasurementConfig.from_dict(
        values["measurement_noise"]
      )
    if "covariance_scales" in values:
      values["covariance_scales"] = tuple(values["covariance_scales"])
    if "gt_pose_std" in values:
      values["gt_pose_std"] = tuple(values["gt_pose_std"])
    return cls(**values)


@dataclass(frozen=True)
class RpvState:
  rotation: torch.Tensor
  position: torch.Tensor
  velocity: torch.Tensor


@dataclass(frozen=True)
class PosteriorInput:
  state: LieState
  factor: torch.Tensor | None = None


class PosteriorProvider(Protocol):
  """Inject a filter or synthetic posterior using measured information only.

  ``measurement`` excludes the previous-action channels. An implementation may
  retain its own per-environment state; reset_mask identifies new collector
  episodes or new imagined rollout slots, never history-padding copies. Starting
  a synthetic rollout is not restoration of a real filter. Full belief providers
  use the separate keyed replay reset and prepare/commit interfaces instead.
  """

  def __call__(
    self,
    *,
    measurement: torch.Tensor,
    previous_action: torch.Tensor,
    reset_mask: torch.Tensor,
  ) -> PosteriorInput: ...


@dataclass(frozen=True)
class ReferenceWindow:
  joint_pos: torch.Tensor
  joint_vel: torch.Tensor
  rotation: torch.Tensor
  position: torch.Tensor
  velocity: torch.Tensor
  local: LocalReference | None = None

  def index(self, rows) -> ReferenceWindow:
    return ReferenceWindow(
      self.joint_pos[rows],
      self.joint_vel[rows],
      self.rotation[rows],
      self.position[rows],
      self.velocity[rows],
      self.local.index(rows) if self.local is not None else None,
    )


@dataclass(frozen=True)
class EpisodeAlignment:
  """Fixed per-episode horizontal transform; never updated by actor inference."""

  rotation: torch.Tensor
  translation: torch.Tensor

  @classmethod
  def identity(cls, batch_size: int, *, device=None, dtype=None) -> EpisodeAlignment:
    return cls(
      torch.eye(3, device=device, dtype=dtype).expand(batch_size, 3, 3).clone(),
      torch.zeros(batch_size, 3, device=device, dtype=dtype),
    )

  def apply(self, reference: ReferenceWindow) -> ReferenceWindow:
    rotation = self.rotation[:, None]
    return ReferenceWindow(
      local=reference.local,
      joint_pos=reference.joint_pos,
      joint_vel=reference.joint_vel,
      rotation=rotation @ reference.rotation,
      position=(rotation @ reference.position.unsqueeze(-1)).squeeze(-1)
      + self.translation[:, None],
      velocity=(rotation @ reference.velocity.unsqueeze(-1)).squeeze(-1),
    )


def apply_alignment(
  reference: ReferenceWindow, alignment: EpisodeAlignment
) -> ReferenceWindow:
  """Apply a saved per-episode transform without modifying shared motion data."""
  return alignment.apply(reference)


def create_episode_alignment(state: RpvState, reference: RpvState) -> EpisodeAlignment:
  """Align initial root yaw and xy; keep source reference height unchanged."""
  _validate_state(state)
  _validate_state(reference)
  yaw = torch.atan2(state.rotation[:, 1, 0], state.rotation[:, 0, 0])
  yaw = yaw - torch.atan2(reference.rotation[:, 1, 0], reference.rotation[:, 0, 0])
  c, s = yaw.cos(), yaw.sin()
  z, o = torch.zeros_like(c), torch.ones_like(c)
  rotation = torch.stack((c, -s, z, s, c, z, z, z, o), dim=-1).reshape(-1, 3, 3)
  delta = state.position - (rotation @ reference.position.unsqueeze(-1)).squeeze(-1)
  translation = torch.cat((delta[:, :2], torch.zeros_like(delta[:, 2:])), dim=-1)
  return EpisodeAlignment(rotation, translation)


def sample_proprio(
  frame: torch.Tensor,
  config: GaussianMeasurementConfig | None = None,
  *,
  generator: torch.Generator | None = None,
) -> torch.Tensor:
  """Sample exactly once from clean ``[g, omega, q-default, qdot, action]``.

  The caller owns the result's lifetime and shares it with actor/filter/replay.
  Replayed measurements must not be passed through this function again.
  """
  width = frame.shape[-1]
  if width <= 6 or (width - 6) % 3:
    raise ValueError("Proprio frame must have 6 + 3*num_joints channels")
  joints = (width - 6) // 3
  sensor_width = 6 + 2 * joints
  config = config or GaussianMeasurementConfig()
  std, _ = config._tensors(joints, device=frame.device, dtype=frame.dtype)
  noise = torch.randn(
    frame.shape[:-1] + (sensor_width,),
    device=frame.device,
    dtype=frame.dtype,
    generator=generator,
  )
  return torch.cat(
    (frame[..., :sensor_width] + noise * std, frame[..., sensor_width:]), dim=-1
  )


def _validate_state(state: RpvState) -> None:
  if state.position.ndim != 2 or state.position.shape[-1] != 3:
    raise ValueError("RpvState.position must have shape (batch, 3)")
  batch = state.position.shape[0]
  if state.rotation.shape != (batch, 3, 3) or state.velocity.shape != (batch, 3):
    raise ValueError("RpvState rotation/velocity shapes must be (batch,3,3)/(batch,3)")
  values = (state.rotation, state.position, state.velocity)
  if any(
    v.device != state.position.device or v.dtype != state.position.dtype for v in values
  ):
    raise ValueError("RpvState components must share dtype and device")
  if not torch.stack([torch.isfinite(v).all() for v in values]).all():
    raise ValueError("RpvState must contain finite values")
  validate_rotation(state.rotation)


def validate_reference_batch(
  reference: ReferenceWindow, *, batch_size: int, like: torch.Tensor, bodies=()
) -> None:
  """Check a complete reference batch with one host decision on the valid path."""
  if reference.local is None:
    raise ValueError("Tracking requires a current and future motion reference")
  shape = (batch_size, 1)
  if (
    reference.joint_pos.ndim != 3
    or reference.joint_pos.shape[:2] != shape
    or reference.joint_vel.shape != reference.joint_pos.shape
    or reference.rotation.shape != (*shape, 3, 3)
    or reference.position.shape != (*shape, 3)
    or reference.velocity.shape != (*shape, 3)
  ):
    raise ValueError(
      "Tracking reference fields must match the current frame for each environment"
    )
  values = (
    reference.joint_pos,
    reference.joint_vel,
    reference.rotation,
    reference.position,
    reference.velocity,
  )
  values += (reference.local.goal, reference.local.y, reference.local.next_joint)
  if any(v.device != like.device or v.dtype != like.dtype for v in values):
    raise ValueError("Reference and state must share dtype and device")
  if not reference.rotation.is_floating_point():
    raise ValueError("Rotation must be a floating-point 3 by 3 matrix")
  finite = torch.stack([torch.isfinite(v).all() for v in values]).all()
  checks = [finite, rotation_valid(reference.rotation).all()]
  if bodies:
    checks.append(torch.stack([torch.isfinite(v).all() for v in bodies]).all())
  if not torch.stack(checks).all():
    if not finite:
      raise ValueError("ReferenceWindow must contain finite values")
    validate_rotation(reference.rotation)
    raise ValueError("Reference bodies must be finite")


def validate_covariance(covariance: torch.Tensor) -> torch.Tensor:
  """Reject invalid covariance, allowing only roundoff-level asymmetry/PSD error."""
  if covariance.shape[-2:] != (9, 9) or not covariance.is_floating_point():
    raise ValueError("RPV/task covariance must be floating point (...,9,9)")
  check_covariance(
    covariance, "Covariance", rtol=64 * torch.finfo(covariance.dtype).eps
  )
  return (covariance + covariance.mT) * 0.5


def encode_covariance(
  covariance: torch.Tensor,
  *,
  std_floor: float = 1e-6,
  scales: tuple[float, float, float] = (1.0, 1.0, 1.0),
) -> torch.Tensor:
  """Per-frame [nine log stds, 36 row-major upper correlations]."""
  if not math.isfinite(std_floor) or std_floor <= 0:
    raise ValueError("std_floor must be finite and positive")
  if len(scales) != 3 or any(not math.isfinite(s) or s <= 0 for s in scales):
    raise ValueError("Covariance scales must be positive")
  covariance = validate_covariance(covariance)
  constants = covariance_encoding_constants(covariance, scales, std_floor)
  return encode_covariance_kernel(covariance, constants)


def covariance_encoding_constants(reference, scales, std_floor):
  """Prepare and validate dtype-specific constants outside a captured rollout."""
  scale = reference.new_tensor(scales).repeat_interleave(3)
  floor = reference.new_tensor(std_floor**2)
  variance = scale.square()
  if not (
    (variance.isfinite() & (variance > 0)).all() & floor.isfinite() & (floor > 0)
  ):
    raise ValueError("Covariance scales/floor are not representable in this dtype")
  rows, cols = torch.triu_indices(9, 9, offset=1, device=reference.device)
  return scale, floor, rows, cols


@lru_cache(maxsize=32)
@torch.inference_mode(False)
def _tracking_encoding_constants(device, dtype, scales, std_floor):
  # Collection can populate the cache under inference_mode or a torch.func
  # transform. Keep ordinary constants that autograd can also save for backward.
  with torch._C._DisableFuncTorch():
    return covariance_encoding_constants(
      torch.empty(0, device=device, dtype=dtype), scales, std_floor
    )


def encode_covariance_kernel(covariance, constants):
  scale, floor, rows, cols = constants
  covariance = (covariance + covariance.mT) * 0.5
  normalized = covariance / (scale[:, None] * scale[None, :])
  std = normalized.diagonal(dim1=-2, dim2=-1).clamp_min(floor).sqrt()
  correlation = normalized / (std.unsqueeze(-1) * std.unsqueeze(-2))
  return torch.cat((std.log(), correlation[..., rows, cols].clamp(-1.0, 1.0)), -1)


def build_actor_features(
  config: EITInputConfig,
  posterior: PosteriorInput | None,
  reference: ReferenceWindow,
) -> tuple[torch.Tensor, torch.Tensor]:
  goal, condition = v8_actor_features(config, posterior, reference)
  if not (goal.isfinite().all() & condition.isfinite().all()):
    raise ValueError("Non-finite tracking actor input")
  return goal, condition


def build_actor_critic_goals_kernel(config, truth, posterior, reference, constants):
  """Tensor-only goals and numerical status for one tracking configuration."""
  goal, condition = v8_actor_features(config, posterior, reference, constants)
  invalid = ~condition.isfinite().all(-1) | ~goal.isfinite().all(-1)
  return goal, condition, privileged_goal(truth, reference), invalid


def perturb_gt_state(truth, noise, config):
  """Apply caller-owned standard Gaussian noise in right SE(3)/body velocity."""
  # Scalar arithmetic stays on device, including eager CUDA graph capture.
  delta = torch.cat(
    (
      noise[..., :3] * config.gt_pose_std[0],
      noise[..., 3:6] * config.gt_pose_std[1],
      noise[..., 6:] * config.gt_velocity_std,
      noise.new_zeros(*noise.shape[:-1], 61),
    ),
    -1,
  )
  return boxplus(truth, delta)


def v8_tracking_frame(sensor, truth, posterior, reference, config, gt_noise=None):
  if config.uses_posterior:
    if posterior is None or posterior.state is None:
      raise ValueError("Tracking history requires a complete posterior state")
    state = posterior.state
  else:
    if gt_noise is None:
      raise ValueError("v8 GT frames require explicitly pre-sampled noise")
    state = perturb_gt_state(truth, gt_noise, config)
  error = root_tracking_error(
    state,
    reference.rotation[..., 0, :, :],
    reference.position[..., 0, :],
    reference.velocity[..., 0, :],
  )
  return torch.cat((sensor, error), -1)


def v8_actor_features(config, posterior, reference, constants=None):
  local = reference.local
  if local is None:
    raise ValueError("v8 requires a current and future motion reference")
  if config.uses_uncertainty:
    if posterior is None or posterior.state is None or posterior.factor is None:
      raise ValueError(
        "Tracking covariance requires a complete posterior state and factor"
      )
    covariance = root_tracking_covariance(
      posterior.state,
      posterior.factor,
      reference.rotation[..., 0, :, :],
      reference.position[..., 0, :],
      reference.velocity[..., 0, :],
    )
    if constants is None:
      constants = _tracking_encoding_constants(
        covariance.device,
        covariance.dtype,
        tuple(config.covariance_scales),
        config.covariance_std_floor,
      )
    features = encode_covariance_kernel(covariance, constants)
  else:
    features = local.goal.new_zeros(*local.goal.shape[:-1], 45)
  return local.goal, torch.cat((features, local.next_joint), -1)
