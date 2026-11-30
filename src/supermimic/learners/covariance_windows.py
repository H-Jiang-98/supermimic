"""Covariance fitting on replay pairs or posterior-anchored v8 windows."""

import math
from collections import defaultdict

import torch

from supermimic.collection_observations import recorded_std
from supermimic.utils.lie_state import LieState, local_error


def process_nll(residual: torch.Tensor, lower: torch.Tensor) -> torch.Tensor:
  """Per-transition negative log density in the right-local tangent coordinates."""
  whitened = torch.linalg.solve_triangular(lower, residual.unsqueeze(-1), upper=False)
  log_scale = lower.diagonal(dim1=-2, dim2=-1).log().sum(-1)
  return log_scale + 0.5 * (
    whitened.square().sum((-2, -1)) + residual.shape[-1] * math.log(2 * math.pi)
  )


def _heading_rows(valid, chunk_size, device=None):
  """Plan sparse updates once per sampled batch, outside the filter loop."""
  groups = defaultdict(list)
  for row, step in valid.detach().cpu().nonzero().tolist():
    groups[row // chunk_size, step].append(row % chunk_size)
  if not groups:
    return {}
  rows = torch.tensor(
    [row for ids in groups.values() for row in ids],
    device=valid.device if device is None else device,
    dtype=torch.long,
  )
  slices = rows.split([len(ids) for ids in groups.values()])
  return dict(zip(groups, slices, strict=True))


def posterior_nll(
  estimator,
  frames,
  anchor,
  heading_rows,
  chunk,
  measurement_std,
  heading_std,
  *,
  transition_jacobian_grad=True,
):
  belief = anchor.detach()
  action, context = frames["action"], frames["sim_ctx"]
  measurement = frames["actor_obs"][:, 1:, :64]
  truth = LieState.from_full(frames["state"][:, 1:])
  headings = frames["heading"][:, 1:]
  if "heading_std" not in frames.keys() and heading_std is not None:
    heading_std = recorded_std(frames, slice(None), heading_std, action)
  skipped = action.new_zeros((), dtype=torch.long)
  scores = []
  histories = frames.get("cov_history", None)
  for step in range(measurement.shape[1]):
    belief = estimator.replay_step_kernel(
      belief,
      action[:, step],
      context[:, step],
      measurement[:, step],
      measurement_std,
      **({"history": histories[:, step]} if histories is not None else {}),
      transition_jacobian_grad=transition_jacobian_grad,
    )
    rows = heading_rows.get((chunk, step))
    if rows is not None:
      std = recorded_std(frames, (rows, step + 1), heading_std, headings)
      if "xy" in frames.keys():
        yaw_valid = frames["heading_valid"][rows, step + 1]
        corrected, _, applied = estimator.correct_planar_kernel(
          belief.index(rows),
          frames["xy"][rows, step + 1],
          headings[rows, step],
          frames["xy_valid"][rows, step + 1],
          yaw_valid,
          std,
        )
        skipped += (yaw_valid & ~applied).sum()
      else:
        corrected, applied = estimator.correct_heading_kernel(
          belief.index(rows), headings[:, step].index_select(0, rows), std
        )
        skipped += (~applied).sum()
      belief = belief.index_copy(rows, corrected)
    error = local_error(belief.mean, truth.index((slice(None), step)))[..., :9]
    scores.append(process_nll(error, belief.covariance_sqrt[..., :9, :9]))
  return torch.stack(scores).mean(), skipped


def covariance_phase(learner, replay, starts, cfg, estimator, heading_std, *, training):
  """One optimizer update or one held-out score; draw starts once on device."""
  horizon = cfg.cov_horizon if training else cfg.cov_validation_horizon
  count = cfg.cov_num_windows if training else cfg.cov_validation_windows
  windowed = cfg.lambda_nll > 0
  draws = count if windowed else count * horizon
  rng = learner.generators["cov_train" if training else "cov_validation"]
  indices = torch.randint(len(starts), (draws,), device=starts.device, generator=rng)
  selected = starts[indices]
  size = cfg.cov_microbatch_size if windowed else learner.cov_cfg.batch_size
  # Gather only packet flags up front, so sparsity planning needs one host read.
  rows = (
    _heading_rows(replay.window_heading_mask(selected, horizon), size)
    if windowed
    else {}
  )
  with_history = learner.dynamics.process_noise_config.use_prio_history_for_cov
  batches = (
    replay.covariance_windows(chunk, horizon, with_cov_history=with_history)
    if windowed
    else (replay.model_windows(chunk, 2, with_cov_history=with_history), None)
    for chunk in selected.split(size)
  )
  metrics = _score_chunks(
    learner, batches, draws, rows, cfg, estimator, heading_std, training=training
  )
  metrics["cov_pair_draws"] = count * horizon
  metrics["cov_window_draws"] = count if windowed else 0
  metrics["available_cov_windows" if windowed else "cov_pairs"] = len(starts)
  return metrics


def score_covariance_batch(
  learner, frames, anchor, cfg, estimator, heading_std, *, training
):
  """Replay a fixed-input update from a saved continuation reference."""
  device = next(learner.noise_head.parameters()).device
  size = cfg.cov_microbatch_size if anchor is not None else learner.cov_cfg.batch_size
  rows = (
    _heading_rows(
      (frames["heading_valid"] | frames.get("xy_valid", False))[:, 1:], size, device
    )
    if anchor is not None
    else {}
  )
  batches = (
    (
      frames[start : start + size].to(device),
      anchor.index(slice(start, start + size)).to(device)
      if anchor is not None
      else None,
    )
    for start in range(0, len(frames), size)
  )
  return _score_chunks(
    learner, batches, len(frames), rows, cfg, estimator, heading_std, training=training
  )


def _score_chunks(
  learner, batches, draws, rows, cfg, estimator, heading_std, *, training
):
  windowed = cfg.lambda_nll > 0
  parameter = next(learner.noise_head.parameters())
  if windowed:
    std = estimator.measurement_config.standard_deviations(
      29, device=parameter.device, dtype=parameter.dtype
    )
  if training:
    learner.begin_covariance_update()
  totals = torch.zeros(3, dtype=torch.float64, device=parameter.device)
  for chunk, (batch, anchor) in enumerate(batches):
    weight = len(batch) / draws
    if windowed:
      data = learner.transition_data(
        batch["state"][:, :-1].flatten(0, 1),
        batch["state"][:, 1:].flatten(0, 1),
        batch["action"][:, :-1].flatten(0, 1),
        batch["sim_ctx"][:, :-1].flatten(0, 1),
        batch["cov_history"][:, :-1].flatten(0, 1)
        if "cov_history" in batch.keys()
        else None,
      )
    else:
      data = learner.residual_data(batch)
    one_step = learner.covariance_loss(data).mean()
    loss = one_step
    totals[0] += one_step.detach().double() * weight
    if windowed:
      root, skipped = posterior_nll(
        estimator,
        batch,
        anchor,
        rows,
        chunk,
        std,
        heading_std,
        transition_jacobian_grad=cfg.cov_fit_transition_jacobian_grad,
      )
      totals[1] += root.detach().double() * weight
      totals[2] += skipped
      loss = one_step + cfg.lambda_nll * (70 / 9) * root
    if training:
      (loss * weight).backward()
  if training:
    learner.finish_covariance_update(totals)
  step_score, window_score, skipped = totals.tolist()
  metrics = {"Loss/process_nll": step_score}
  if windowed:
    metrics["Loss/posterior_rpv9_nll"] = window_score
    metrics["heading_corrections_skipped"] = int(skipped)
  return metrics
