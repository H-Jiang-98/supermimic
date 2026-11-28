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
from supermimic.utils.lie_state import LieState
from supermimic.validation.config import scenario_seed
from supermimic.validation.nominal_runtime import NominalRuntime

ROUTES = {
  "GT": ("gt", None),
  "GT-Estimated": ("gt", "mean"),
  "Mean-in-Loop": ("mean", "mean"),
  "Belief-in-Loop": ("belief", "belief"),
}


class HeadingObservations:
  def __init__(self, scenarios, steps, hz, dt, device):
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
    phase = torch.stack(phases).to(device)
    t = torch.arange(steps, device=device)[:, None]
    self.valid = (t * dt * hz + phase).floor() > ((t - 1) * dt * hz + phase).floor()
    self.noise = torch.stack(samples, dim=1).to(device)
    self.gt_noise = torch.stack(perturbations, dim=1).to(device)

  def correct(
    self, estimator, belief, bad, truth, active, frame, noise_ids, std, applied=None
  ):
    valid = self.valid[frame, noise_ids] & active & ~bad
    # The training filter rejects a vertical forward axis. Isolate the affected row.
    horizontal = belief.mean.rotation[..., :2, 0].square().sum(-1)
    singular = horizontal <= torch.finfo(horizontal.dtype).eps
    bad = bad | (valid & singular)
    ids = (valid & ~singular).nonzero().flatten()
    if not len(ids):
      return belief, bad
    yaw = (
      estimator.heading_observation(truth.index(ids))
      + std * self.noise[frame, noise_ids[ids]]
    )
    corrected = estimator.correct_heading(
      belief.index(ids), torch.atan2(yaw.sin(), yaw.cos()), std
    )
    if applied is not None:
      applied[ids] = True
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
  v8_tracking = True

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
