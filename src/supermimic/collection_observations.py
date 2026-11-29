"""Collector-owned v8 random streams; packet scheduling stays out of imagination."""

import torch

from supermimic.utils.lie_state import heading_measurement


class CollectionObservations:
  def __init__(self, config, device, seed):
    self.config = config
    # Per log interval: rejected scheduled packets, rejected filter corrections.
    self.heading_skips = torch.zeros(2, dtype=torch.long, device=device)
    self.generators = {}
    for offset, name in enumerate(("heading", "gt"), 101):
      generator = torch.Generator(device=device)
      generator.manual_seed((seed + offset) % (2**63 - 1))
      self.generators[name] = generator
    inputs = getattr(config, "estimator_inputs", None)
    if getattr(inputs, "policy_version", None) == "v9":
      self.generators["xy"] = torch.Generator(device=device).manual_seed(
        (seed + 103) % (2**63 - 1)
      )
    self.rate = self.phase = None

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
    rate = cfg.heading_rate_hz[0] + random[..., 0] * (
      cfg.heading_rate_hz[1] - cfg.heading_rate_hz[0]
    )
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
    yaw, usable = heading_measurement(truth.rotation, cfg.heading_std * noise)
    self.heading_skips[0].add_((scheduled & ~usable).sum())
    valid = scheduled & usable
    packet = (torch.where(valid, yaw, 0), valid)
    if "xy" in self.generators:
      xy = truth.position[..., :2] + cfg.xy_std * torch.randn(
        *shape,
        2,
        dtype=random.dtype,
        device=random.device,
        generator=self.generators["xy"],
      )
      xy_valid = scheduled & torch.isfinite(xy).all(-1)
      return (*packet, torch.where(xy_valid[..., None], xy, 0), xy_valid)
    return packet

  def filter_inputs(self, packet):
    values = dict(
      heading=packet[0], heading_mask=packet[1], heading_std=self.config.heading_std
    )
    if len(packet) == 4:
      values.update(xy=packet[2], xy_mask=packet[3], xy_std=self.config.xy_std)
    return values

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


def fuse_recorded_packet(estimator, belief, frames, index, external_std):
  """Replay one stored observation after the proprioceptive correction."""
  if "heading" not in frames.keys():
    return belief
  device = belief.mean.position.device
  yaw = frames["heading"][index].to(device)
  valid = frames["heading_valid"][index].to(device)
  std = yaw.new_tensor(external_std).reshape(-1)
  if "xy" in frames.keys():
    return estimator.correct_planar_kernel(
      belief,
      frames["xy"][index].to(device),
      yaw,
      frames["xy_valid"][index].to(device),
      valid,
      std,
    )[0]
  rows = valid.nonzero().flatten()
  if not rows.numel():
    return belief
  corrected, _ = estimator.correct_heading_kernel(belief.index(rows), yaw[rows], std)
  return belief.index_copy(rows, corrected)
