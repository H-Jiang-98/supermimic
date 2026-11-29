"""Fixed-frequency v8 tracking inputs for the nominal MuJoCo evaluation."""

# PyTorch dynamically re-exports its public tensor operations.
# pyright: reportPrivateImportUsage=false

from dataclasses import replace

import torch

from supermimic.estimator import belief_invalid
from supermimic.estimator_inputs import (
  covariance_encoding_constants,
  v8_actor_features,
  v8_tracking_frame,
)
from supermimic.measurement_frequency import noise_range
from supermimic.utils.lie_state import (
  heading_measurement,
  heading_projection_valid,
)
from supermimic.validation.config import scenario_seed
from supermimic.validation.nominal_runtime import NominalRuntime

ROUTES = {
  "GT": ("gt", None),
  "GT-Estimated": ("gt", "mean"),
  "Mean-in-Loop": ("mean", "mean"),
  "Belief-in-Loop": ("belief", "belief"),
}


class HeadingObservations:
  def __init__(self, scenarios, steps, hz, dt, device, xy_std=None, heading_std=0.08):
    def generator(sha, seed, purpose):
      return torch.Generator().manual_seed(scenario_seed(0, sha, seed, purpose))

    phases, samples, perturbations = [], [], []
    for sha, seed in scenarios:
      phases.append(torch.rand((), generator=generator(sha, seed, "heading-phase")))
      # Complete 16-float normal blocks make prefixes independent of batch horizon.
      samples.append(
        torch.randn(steps, 16, generator=generator(sha, seed, "heading-noise"))[
          :, 0
        ].clone()
      )
      perturbations.append(
        torch.randn(steps, 16, generator=generator(sha, seed, "gt-noise"))[
          :, :9
        ].contiguous()
      )

    def sample_std(value, name):
      bounds = noise_range(value, name)
      if len(bounds) == 1:
        return torch.full((), bounds[0], device=device).expand(steps, len(scenarios))
      return torch.stack(
        [
          torch.empty(steps).uniform_(*bounds, generator=generator(sha, seed, name))
          for sha, seed in scenarios
        ],
        dim=1,
      ).to(device)

    self.heading_std = sample_std(heading_std, "heading_std")
    self.xy_std = None if xy_std is None else sample_std(xy_std, "xy_std")
    if xy_std is not None:
      self.xy_noise = torch.stack(
        [
          torch.randn(steps, 16, generator=generator(sha, seed, "xy-noise"))[:, :2]
          for sha, seed in scenarios
        ],
        dim=1,
      ).to(device)
    phase = torch.stack(phases).to(device)
    t = torch.arange(steps, device=device)[:, None]
    self.valid = (t * dt * hz + phase).floor() > ((t - 1) * dt * hz + phase).floor()
    self.noise = torch.stack(samples, dim=1).to(device)
    self.gt_noise = torch.stack(perturbations, dim=1).to(device)

  def planar_availability(self, truth, prior, live, frame, noise_ids):
    """Pilot eligibility before scheduling or fusion, for independent packet audits."""
    assert self.xy_std is not None
    xy = (
      truth.position[:, :2]
      + self.xy_std[frame, noise_ids, None] * self.xy_noise[frame, noise_ids]
    )
    xy_available = (
      live
      & xy.isfinite().all(-1)
      & prior.position[:, :2].isfinite().all(-1)
      & prior.rotation.isfinite().all(dim=(-2, -1))
    )
    yaw_available = (
      live
      & heading_projection_valid(truth.rotation)
      & heading_projection_valid(prior.rotation)
      & (self.heading_std[frame, noise_ids] * self.noise[frame, noise_ids]).isfinite()
    )
    return torch.stack((xy_available, yaw_available), dim=-1)

  def scheduled_rows(self, noise_ids):
    """Plan sparse filter batches for the complete fixed-frequency tape."""
    schedule = self.valid.index_select(1, noise_ids)
    rows = schedule.nonzero()[:, 1].contiguous()
    return rows.split(schedule.sum(1).tolist())

  def correct(
    self,
    estimator,
    belief,
    bad,
    truth,
    active,
    frame,
    noise_ids,
    applied=None,
    xy_applied=None,
    *,
    scheduled_rows=None,
  ):
    # Standalone calls can process the complete batch. The study runner supplies
    # sparse row views prepared once, including empty views on unscheduled ticks.
    ids = (
      torch.arange(len(active), device=active.device)
      if scheduled_rows is None
      else scheduled_rows
    )
    if not ids.numel():
      return belief, bad
    source = noise_ids[ids]
    truth = truth.index(ids)
    prior = belief.index(ids)
    valid = self.valid[frame, source] & active[ids] & ~bad[ids]
    std = self.heading_std[frame, source].to(truth.position)
    yaw, usable = heading_measurement(truth.rotation, std * self.noise[frame, source])
    yaw_valid = valid & usable
    # A failed filter row may have an unusable factor. Keep it out of the
    # batched linear algebra and put its original factor back after correction.
    lower = prior.covariance_sqrt
    safe_prior = replace(
      prior,
      covariance_sqrt=torch.where(
        valid[:, None, None],
        lower,
        torch.eye(lower.shape[-1], device=lower.device, dtype=lower.dtype),
      ),
    )
    if self.xy_std is None:
      corrected, fused = estimator.correct_heading_kernel(
        safe_prior, yaw.masked_fill(~yaw_valid, float("nan")), std[:, None]
      )
      used = fused
    else:
      xy_std = self.xy_std[frame, source].to(truth.position)
      xy = truth.position[:, :2] + xy_std[:, None] * self.xy_noise[frame, source]
      corrected, xy_used, fused = estimator.correct_planar_kernel(
        safe_prior,
        xy,
        yaw,
        valid,
        yaw_valid,
        torch.stack((xy_std, xy_std, std), -1),
      )
      if xy_applied is not None:
        xy_applied[ids] = xy_used
      used = xy_used | fused
    if applied is not None:
      applied[ids] = fused
    bad[ids] |= used & belief_invalid(corrected)
    corrected = replace(
      corrected,
      covariance_sqrt=torch.where(
        valid[:, None, None], corrected.covariance_sqrt, lower
      ),
    )
    return belief.index_copy(ids, corrected), bad


class TrackingV8Runtime(NominalRuntime):
  routes = ROUTES

  def __init__(self, *args, **kwargs):
    super().__init__(*args, **kwargs)
    # The generic eval GT configuration consumes an estimated state. The native
    # GT route instead needs the same explicit perturbation as v8 collection.
    self.gt_frame_config = replace(self.inputs["gt"], mode="train")
    cfg = self.inputs["belief"]
    self.encoding = covariance_encoding_constants(
      self.context, cfg.covariance_scales, cfg.covariance_std_floor
    )

  def actor_inputs(
    self, sensor, current, modes, filters, beliefs, live, noise_ids, frame
  ):
    reference = self.wms["mean"].representation.reference_window(
      self.motion, self.cmd.time_steps, self.cmd.reference_alignment
    )
    frames = sensor.new_zeros(len(sensor), 102)
    condition = sensor.new_zeros(len(sensor), 45 + 29)
    filter_slices = dict(filters)
    for mode, sl in modes.items():
      if not live[sl].any():
        continue
      actor, estimator = self.routes[mode]
      cfg = self.inputs[actor]
      posterior = perturbation = None
      if estimator:
        offset = filter_slices[estimator].start
        subset = slice(sl.start - offset, sl.stop - offset)
        posterior = beliefs[estimator].index(subset).to_actor_input()
        frame_config = self.inputs[estimator]
      else:
        perturbation = self.gt_noise[frame, noise_ids[sl]]
        frame_config = self.gt_frame_config
      ref = reference.index(sl)
      frames[sl] = v8_tracking_frame(
        sensor[sl], current.index(sl), posterior, ref, frame_config, perturbation
      )
      _, condition[sl] = v8_actor_features(cfg, posterior, ref, self.encoding)
    return frames, reference.local.goal[: len(sensor)], condition
