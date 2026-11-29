"""Record right-local root factors and same-tick heading diagnostics for v8."""

# PyTorch dynamically re-exports public tensor operations.
# pyright: reportPrivateImportUsage=false

import numpy as np
import torch

from supermimic.utils.lie_state import heading_measurement
from supermimic.validation.nominal import atomic_npz, tracking_digest

# Compact state record: truth and mean R,p,v, lower triangle of RPV9, packet data.
HEADING_WIDTH = 81
PLANAR_WIDTH = HEADING_WIDTH + 3
TRIL = torch.tril_indices(9, 9)


class RootHistory:
  def __init__(self, plans, device, planar=False):
    self.planar = planar
    width = PLANAR_WIDTH + 2 if planar else HEADING_WIDTH + 1
    self.rows = [np.empty((n + 1, width), np.float32) for n in plans]
    self.indices = TRIL.to(device)
    self.pending = []
    self.start = 0

  def append(
    self,
    truth,
    pre,
    post,
    estimator,
    scheduled,
    noise,
    applied,
    xy_applied=None,
    heading_std=None,
    xy_std=None,
  ):
    angle, usable = heading_measurement(truth.rotation, noise)
    before, defined = heading_measurement(pre.mean.rotation, torch.zeros_like(noise))
    jac = estimator.heading_jacobian(pre.mean, validate=False)[..., 0, :3]
    sigma = (jac[:, None] @ pre.covariance_sqrt[:, :3, :3]).norm(dim=(-1, -2))
    before = before.masked_fill(~defined, float("nan"))
    packet = torch.stack(
      (
        scheduled,
        usable & scheduled,
        applied,
        before,
        sigma.masked_fill(~defined, float("nan")),
        angle,
      ),
      -1,
    )
    if self.planar:
      if xy_applied is None:  # Terminal proprioceptive update.
        xy_applied = torch.zeros_like(applied)
      packet = torch.cat((packet, xy_applied[:, None], pre.mean.position[:, :2]), -1)
    # The terminal proprioceptive-only row has no external packet.
    stds = [heading_std] + ([xy_std] if self.planar else [])
    packet = torch.cat(
      (
        packet,
        *(torch.zeros_like(noise[:, None]) if v is None else v[:, None] for v in stds),
      ),
      -1,
    )
    fields = []
    for state in (truth, post.mean):
      fields.extend((state.rotation.flatten(1), state.position, state.velocity))
    i, j = self.indices
    self.pending.append(torch.cat((*fields, post.covariance_sqrt[:, i, j], packet), -1))
    if len(self.pending) == 64:
      self.flush()

  def flush(self):
    if self.pending:
      block = torch.stack(self.pending, dim=1).cpu().numpy()
      for row, values in zip(self.rows, block, strict=True):
        dest = row[self.start : self.start + len(values)]
        dest[:] = values[: len(dest)]
      self.start += len(self.pending)
      self.pending.clear()

  def save(self, idx, output, manifest, scenario, frames, status, dt):
    self.flush()
    n = len(frames)
    if self.start < n + 1:
      raise ValueError(f"Missing terminal state for {scenario}")
    values = self.rows[idx][: n + 1]
    atomic_npz(
      scenario.path(output / "posterior"),
      states=values,
      dt=dt,
      identity=manifest["identity"],
      status=status,
      tracking_sha256=tracking_digest(frames),
    )


def read_states(output, manifest, scenario, status, frames):
  with np.load(scenario.path(output / "posterior"), allow_pickle=False) as f:
    if (
      f["identity"].item() != manifest["identity"]
      or f["status"].item() != status
      or f["tracking_sha256"].item() != tracking_digest(frames)
    ):
      raise ValueError(f"Mismatched posterior for {scenario}")
    data = f["states"]
    dt = float(f["dt"])
    planar = "xy_std" in manifest
    width = PLANAR_WIDTH if planar else HEADING_WIDTH
    if manifest["root_posterior"].endswith("-v2"):
      width += 1 + planar
    if data.shape != (len(frames) + 1, width) or not np.isfinite(dt) or dt <= 0:
      raise ValueError(f"Invalid posterior shape or timestep for {scenario}")
    if manifest["root_posterior"].endswith("-v2"):
      std = data[:-1, -(1 + planar) :]
      if not (np.isfinite(std) & (std > 0)).all():
        raise ValueError(f"Invalid packet standard deviations for {scenario}")
    if not np.isfinite(data[:, :78]).all():
      raise ValueError(f"Nonfinite state for {scenario}")
    return data, dt
