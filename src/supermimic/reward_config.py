"""Reward semantics and coefficients shared by simulation and imagination."""

from dataclasses import asdict, dataclass, fields
from math import isfinite
from typing import Literal


@dataclass(frozen=True)
class TrackingScales:
  motion_global_root_pos: float = 0.3
  motion_global_root_ori: float = 0.4
  motion_body_pos: float = 0.3
  motion_body_ori: float = 0.4
  motion_body_lin_vel: float = 1.0
  motion_body_ang_vel: float = 3.14

  def __post_init__(self):
    if any(
      type(v) not in (float, int) or not isfinite(v) or v <= 0
      for v in asdict(self).values()
    ):
      raise ValueError("Tracking reward stds must be finite and positive")


@dataclass(frozen=True)
class TrackingRewardCfg:
  reward_version: Literal["v1", "v2"] = "v2"
  motion_global_root_pos: float = 0.5
  motion_global_root_ori: float = 0.5
  motion_body_pos: float = 1.0
  motion_body_ori: float = 1.0
  motion_body_lin_vel: float = 1.0
  motion_body_ang_vel: float = 1.0
  action_rate_l2: float = -0.1
  joint_limit: float = -2.0
  std: TrackingScales = TrackingScales()

  @classmethod
  def from_dict(cls, raw: dict):
    """Read a complete snapshot, including the six scoring scales."""
    if not isinstance(raw, dict) or set(raw) != {f.name for f in fields(cls)}:
      raise ValueError("Incomplete or unknown tracking reward settings")
    scales = raw["std"]
    if not isinstance(scales, dict) or set(scales) != {
      f.name for f in fields(TrackingScales)
    }:
      raise ValueError("Incomplete or unknown tracking reward stds")
    return cls(**{**raw, "std": TrackingScales(**scales)})

  @classmethod
  def legacy(cls, terms: dict | None = None):
    """Pre-versioned W&B runs can retain resolved environment overrides."""
    weights, scales = {}, {}
    for name, term in (terms or {}).items():
      if name not in REWARD_WEIGHTS:
        continue
      if term is None:
        weights[name] = 0.0
        continue
      if "weight" in term:
        weights[name] = term["weight"]
      params = term.get("params") or {}
      if hasattr(TrackingScales, name) and "std" in params:
        scales[name] = params["std"]
    return cls(reward_version="v1", std=TrackingScales(**scales), **weights)

  def __post_init__(self):
    if self.reward_version not in ("v1", "v2"):
      raise ValueError("reward_version must be v1 or v2")
    if not isinstance(self.std, TrackingScales):
      raise ValueError("Invalid reward std configuration")
    weights = [getattr(self, name) for name in REWARD_WEIGHTS]
    if any(type(v) not in (int, float) or not isfinite(v) for v in weights):
      raise ValueError("Reward weights must be finite numbers")
    if self.action_rate_l2 > 0 or self.joint_limit > 0:
      raise ValueError(
        "Unbounded action-rate and joint-limit costs require nonpositive weights"
      )
    if not any(getattr(self, term.name) > 0 for term in fields(self.std)):
      raise ValueError("At least one tracking reward needs a positive weight")


REWARD_WEIGHTS = tuple(
  f.name for f in fields(TrackingRewardCfg) if f.name not in ("reward_version", "std")
)

DEFAULT_TRACKING_REWARD = TrackingRewardCfg()
