"""Fixed-frequency v8 tracking inputs for the nominal MuJoCo evaluation."""

# PyTorch dynamically re-exports its public tensor operations.
# pyright: reportPrivateImportUsage=false

from dataclasses import fields, replace

import torch

from supermimic.belief import BeliefState
from supermimic.estimator import belief_invalid
from supermimic.estimator_inputs import (
  covariance_encoding_constants,
  v8_actor_features,
  v8_tracking_frame,
)
from supermimic.utils.lie_state import (
  LieState,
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
  def __init__(self, scenarios, steps, hz, dt, device, xy_std=None):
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
    self.xy_std = xy_std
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

  def planar_availability(self, truth, prior, live, frame, noise_ids, heading_std):
    """Pilot eligibility before scheduling or fusion, for independent packet audits."""
    xy = truth.position[:, :2] + self.xy_std * self.xy_noise[frame, noise_ids]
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
      & (heading_std * self.noise[frame, noise_ids]).isfinite()
    )
    return torch.stack((xy_available, yaw_available), dim=-1)

  def correct(
    self,
    estimator,
    belief,
    bad,
    truth,
    active,
    frame,
    noise_ids,
    std,
    applied=None,
    xy_applied=None,
  ):
    valid = self.valid[frame, noise_ids] & active & ~bad
    yaw, usable = heading_measurement(
      truth.rotation, std * self.noise[frame, noise_ids]
    )
    if self.xy_std is None:
      ids = (valid & usable).nonzero().flatten()
      if not len(ids):
        return belief, bad
      corrected, fused = estimator.correct_heading(
        belief.index(ids), yaw[ids], std, return_applied=True
      )
    else:
      xy = truth.position[:, :2] + self.xy_std * self.xy_noise[frame, noise_ids]
      xy_valid = torch.isfinite(xy).all(-1)
      ids = (valid & (usable | xy_valid)).nonzero().flatten()
      if not len(ids):
        return belief, bad
      corrected, xy_used, fused = estimator.correct_planar_kernel(
        belief.index(ids),
        xy[ids],
        yaw[ids],
        xy_valid[ids],
        usable[ids],
        xy.new_tensor([self.xy_std, self.xy_std, std]),
      )
      if xy_applied is not None:
        xy_applied[ids] = xy_used
    if applied is not None:
      applied[ids] = fused
    bad[ids] |= belief_invalid(corrected)
    mean = LieState(
      *(
        getattr(belief.mean, f.name).index_copy(0, ids, getattr(corrected.mean, f.name))
        for f in fields(belief.mean)
      )
    )
    return BeliefState(
      mean,
      covariance_sqrt=belief.covariance_sqrt.index_copy(
        0, ids, corrected.covariance_sqrt
      ),
    ), bad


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
