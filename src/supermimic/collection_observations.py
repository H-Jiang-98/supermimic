"""Collector-owned random streams for EIT external measurements and GT noise."""

import math

import torch

from supermimic.measurement_frequency import noise_range
from supermimic.utils.lie_state import heading_measurement


class CollectionObservations:
  def __init__(self, config, device, seed):
    self.config = config
    # Per log interval: rejected scheduled packets, rejected filter corrections.
    self.heading_skips = torch.zeros(2, dtype=torch.long, device=device)
    offsets = {"heading": 101, "gt": 102}
    self.std_ranges = {"heading_std": noise_range(config.heading_std, "heading_std")}
    inputs = getattr(config, "estimator_inputs", None)
    if getattr(inputs, "policy_version", None) == "v9":
      offsets["xy"] = 103
      self.std_ranges["xy_std"] = noise_range(config.xy_std, "xy_std")
    # Fixed noise needs no new stream, preserving historical checkpoint RNG keys.
    for name, offset in (("heading_std", 104), ("xy_std", 105)):
      if len(self.std_ranges.get(name, ())) == 2:
        offsets[name] = offset
    self.generators = {
      name: torch.Generator(device=device).manual_seed((seed + offset) % (2**63 - 1))
      for name, offset in offsets.items()
    }
    self.rate = self.phase = None

  def _sample_std(self, name, reference):
    bounds = self.std_ranges[name]
    if len(bounds) == 1:
      return reference.new_full((), bounds[0]).expand_as(reference)
    return reference.new_empty(reference.shape).uniform_(
      *bounds, generator=self.generators[name]
    )

  def packet(self, truth, reset, time_index, dt):
    cfg = self.config
    shape = truth.position.shape[:-1]
    # Fixed-size device draws avoid nonzero() and host reads in the scheduler.
    random = torch.rand(
      *shape,
      3,
      device=truth.position.device,
      dtype=truth.position.dtype,
      generator=self.generators["heading"],
    )
    lo, hi = cfg.heading_rate_hz
    if lo == hi or getattr(cfg, "heading_rate_sampling", "log_uniform") == "uniform":
      rate = lo + random[..., 0] * (hi - lo)
    else:
      rate = (math.log(lo) + random[..., 0] * (math.log(hi) - math.log(lo))).exp()
    rate = torch.where(random[..., 1] < cfg.heading_dropout_probability, 0, rate)
    if self.rate is None:
      self.rate, self.phase = rate, random[..., 2]
    else:
      assert self.phase is not None
      self.rate = torch.where(reset, rate, self.rate)
      self.phase = torch.where(reset, random[..., 2], self.phase)
    now = time_index * dt * self.rate + self.phase
    before = (time_index - 1) * dt * self.rate + self.phase
    scheduled = (self.rate > 0) & (now.floor() > before.floor())
    noise = torch.randn(
      *shape,
      device=random.device,
      dtype=random.dtype,
      generator=self.generators["heading"],
    )
    heading_std = self._sample_std("heading_std", noise)
    yaw, usable = heading_measurement(truth.rotation, heading_std * noise)
    self.heading_skips[0].add_((scheduled & ~usable).sum())
    valid = scheduled & usable
    packet = dict(
      heading=torch.where(valid, yaw, 0), heading_valid=valid, heading_std=heading_std
    )
    if "xy" in self.generators:
      xy_std = self._sample_std("xy_std", noise)
      xy = truth.position[..., :2] + xy_std[..., None] * torch.randn(
        *shape,
        2,
        dtype=random.dtype,
        device=random.device,
        generator=self.generators["xy"],
      )
      xy_valid = scheduled & torch.isfinite(xy).all(-1)
      packet.update(
        xy=torch.where(xy_valid[..., None], xy, 0), xy_valid=xy_valid, xy_std=xy_std
      )
    return packet

  def gt_noise(self, reference):
    return torch.randn(
      *reference.shape[:-1],
      9,
      device=reference.device,
      dtype=reference.dtype,
      generator=self.generators["gt"],
    )

  def state_dict(self):
    return {name: generator.get_state() for name, generator in self.generators.items()}

  def validate_state_dict(self, state):
    if not isinstance(state, dict) or state.keys() != self.generators.keys():
      raise ValueError("Collection RNG streams mismatch")
    for name, value in state.items():
      if (
        not isinstance(value, torch.Tensor)
        or value.dtype != torch.uint8
        or value.ndim != 1
      ):
        raise ValueError("Invalid collection RNG state")
      torch.Generator(device=self.generators[name].device).set_state(value.cpu())

  def load_state_dict(self, state):
    self.validate_state_dict(state)
    for name, value in state.items():
      self.generators[name].set_state(value.cpu())
    # A checkpoint starts new physical episodes, like the replay and provider.
    self.rate = self.phase = None


def recorded_std(frames, index, fallback, reference):
  """Return row-specific noise factors or the fixed noise of a legacy record."""
  if "heading_std" not in frames.keys():
    if fallback is None:
      raise ValueError("Missing external measurement standard deviation in replay")
    fixed = (
      fallback.to(reference)
      if isinstance(fallback, torch.Tensor)
      else reference.new_tensor(fallback)
    )
    return fixed.reshape(-1)
  yaw = frames["heading_std"][index].to(reference)
  if "xy" in frames.keys():
    xy = frames["xy_std"][index].to(reference)
    return torch.stack((xy, xy, yaw), -1)
  return yaw.unsqueeze(-1)


def recorded_packet_schedule(frames):
  """Read availability once for a sequential single-episode replay."""
  if "heading_valid" not in frames.keys():
    return ()
  valid = frames["heading_valid"]
  if "xy_valid" in frames.keys():
    valid = valid | frames["xy_valid"]
  return valid.tolist()


def fuse_recorded_packet(estimator, belief, frames, index, external_std):
  """Replay one stored observation after the proprioceptive correction."""
  if "heading" not in frames.keys():
    return belief
  device = belief.mean.position.device
  yaw = frames["heading"][index].to(device)
  valid = frames["heading_valid"][index].to(device)
  std = recorded_std(frames, index, external_std, yaw)
  if "xy" in frames.keys():
    return estimator.correct_planar_kernel(
      belief,
      frames["xy"][index].to(device),
      yaw,
      frames["xy_valid"][index].to(device),
      valid,
      std,
    )[0]
  # Replay prefixes normally contain one row. The kernel already preserves rows
  # with undefined yaw, so a device mask avoids a host read on each replay step.
  return estimator.correct_heading_kernel(
    belief, yaw.masked_fill(~valid, float("nan")), std
  )[0]
