"""Initial belief configuration shared by the launcher and the filter."""

import hashlib
import json
import math
from dataclasses import dataclass


def _positive_std(value, name):
  if type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
    raise ValueError(f"{name} requires finite positive standard deviations")
  return float(value)


@dataclass(frozen=True)
class InitialPriorConfig:
  """Six group stds for isotropic pose, or six pose axes followed by four groups."""

  std: tuple[float, ...] = (0.03, 0.03, 0.20, 0.12, 0.006, 0.30)
  names = (
    "attitude",
    "position",
    "body_linear_velocity",
    "angular_velocity",
    "joint_position",
    "joint_velocity",
  )

  def __post_init__(self):
    if not isinstance(self.std, (tuple, list)) or len(self.std) not in (6, 10):
      raise ValueError(
        "Initial prior requires six group or ten axis/group standard deviations"
      )
    values = tuple(_positive_std(v, "Initial prior") for v in self.std)
    if (
      len(values) == 10
      and values[:3] == (values[0],) * 3
      and values[3:6] == (values[3],) * 3
    ):
      values = (values[0], values[3], *values[6:])
    object.__setattr__(self, "std", values)

  @classmethod
  def from_settings(cls, settings):
    if unknown := settings.keys() - set(cls.names):
      raise ValueError(f"Unknown initial_belief fields: {sorted(unknown)}")
    values = []
    for name, default in zip(cls.names, cls.std, strict=True):
      value = settings.get(name, default)
      if name in ("attitude", "position"):
        axes = value if isinstance(value, (tuple, list)) else (value,) * 3
        if len(axes) != 3:
          raise ValueError(
            f"initial_belief.{name} expects a scalar or three axis standard deviations"
          )
        values.extend(_positive_std(v, name) for v in axes)
      else:
        values.append(_positive_std(value, name))
    return cls(tuple(values))

  @property
  def pose_axes(self):
    if len(self.std) == 6:
      return (self.std[0],) * 3 + (self.std[1],) * 3
    return self.std[:6]

  @property
  def settings(self):
    axes = self.pose_axes
    return dict(zip(self.names, (axes[:3], axes[3:], *self.std[-4:]), strict=True))

  @property
  def initialization_suffix(self):
    if self.std == InitialPriorConfig.std:
      return ""
    digest = hashlib.sha256(json.dumps(self.std).encode()).hexdigest()
    return f"_prior{digest[:16]}"
