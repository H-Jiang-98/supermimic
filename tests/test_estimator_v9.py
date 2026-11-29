"""Joint planar localization in the right-local filter and in collected replay."""

from dataclasses import replace

import pytest
import torch

from supermimic.belief import BeliefState
from supermimic.collection_observations import (
  CollectionObservations,
  fuse_recorded_packet,
)
from supermimic.learners.covariance_windows import _heading_rows, posterior_nll
from supermimic.utils.lie_state import LieState, boxplus, reset_jacobian, so3_exp
from supermimic.validation.metrics import posterior_values
from tests.test_estimator_belief_filter import _fixture
from tests.test_estimator_v8 import v8_training


@pytest.mark.parametrize("azimuth", [1.57079632679, 3.13])
def test_joint_correction_matches_numerical_jacobian_and_dense_filter(azimuth):
  estimator, prior, _, _ = _fixture(batch=1, dtype=torch.float64)
  rotation = so3_exp(torch.tensor([[0.0, 0.0, azimuth]], dtype=torch.float64))
  mean = replace(prior.mean, rotation=rotation)
  prior = BeliefState(mean, covariance_sqrt=prior.covariance_sqrt)

  def observe(delta):
    state = boxplus(mean, delta)
    return torch.cat(
      (state.position[:, :2], estimator.heading_observation(state)[:, None]), -1
    )

  perturbations = torch.eye(70, dtype=torch.float64) * 1e-6
  h = ((observe(perturbations) - observe(-perturbations)) / 2e-6).T
  std = rotation.new_tensor([0.05, 0.05, 0.03])
  innovation = rotation.new_tensor([0.1, -0.2, 0.03])
  cov = prior.covariance[0]
  gain = torch.linalg.solve(h @ cov @ h.T + std.square().diag(), h @ cov).T
  delta = (gain @ innovation)[None]
  reset = reset_jacobian(delta)
  expected = reset @ (cov - gain @ h @ cov) @ reset.mT
  valid = torch.tensor([True])
  yaw = estimator.heading_observation(mean) + innovation[2]
  result, pos_used, yaw_used = estimator.correct_planar_kernel(
    prior,
    mean.position[:, :2] + innovation[:2],
    yaw.sin().atan2(yaw.cos()),
    valid,
    valid,
    std,
  )
  assert pos_used.all() and yaw_used.all()
  torch.testing.assert_close(result.mean.to_full(), boxplus(mean, delta).to_full())
  torch.testing.assert_close(result.covariance, expected)


def test_invalid_components_and_missing_rows():
  estimator, prior, _, _ = _fixture(batch=3, dtype=torch.float64)
  rotation = prior.mean.rotation.clone()
  rotation[0] = rotation.new_tensor([[0, 0, 1], [0, 1, 0], [-1, 0, 0]])
  prior = BeliefState(
    replace(prior.mean, rotation=rotation), covariance_sqrt=prior.covariance_sqrt
  )
  xy = prior.mean.position[:, :2] + 0.3
  xy[1] = float("nan")
  scheduled = torch.tensor([True, True, False])
  yaw = rotation.new_tensor([0.3, 0.1, 0.4])
  result, xy_used, yaw_used = estimator.correct_planar_kernel(
    prior, xy, yaw, scheduled, scheduled, rotation.new_full((3,), 0.05)
  )
  assert xy_used.tolist() == [True, False, False]
  assert yaw_used.tolist() == [False, True, False]
  assert (result.mean.position[0, :2] - xy[0]).norm() < (
    prior.mean.position[0, :2] - xy[0]
  ).norm()
  heading = estimator.correct_heading(prior.index([1]), yaw[1:2], 0.05)
  torch.testing.assert_close(result.mean.to_full()[1], heading.mean.to_full()[0])
  torch.testing.assert_close(result.covariance[1], heading.covariance[0])
  assert torch.equal(result.mean.to_full()[2], prior.mean.to_full()[2])
  assert torch.equal(result.covariance_sqrt[2], prior.covariance_sqrt[2])


def test_full_replay_successor_matches_online_posterior():
  loop = v8_training(buffer_size=8, version="v9", store_compact_cov=False)
  runner = loop.runner
  runner.cfg.heading_rate_hz = (50.0, 50.0)
  runner.cfg.xy_std = (0.01, 0.09)
  runner.cfg.heading_std = (0.02, 0.20)
  runner.collection_observations = CollectionObservations(runner.cfg, "cpu", 37)
  # Keep model normalization fixed throughout this online/replay parity check.
  loop.refresh_collection()
  for _ in range(5):
    runner.step()
  replay = runner.replay_buffer
  starts = replay.covariance_window_starts([1], 1)
  frames, anchor = replay.covariance_windows(starts, 1)
  valid = replay.window_heading_mask(starts, 1)
  assert valid.all()
  # Scores use the online successor posterior, independently of the replay kernel.
  _, successor = replay.covariance_windows(starts + starts.new_tensor([0, 1]), 0)
  truth = LieState.from_full(frames["state"][:, 1])
  expected = posterior_values(successor, truth)[:, 3].mean()
  estimator = runner.posterior_provider.estimator
  frames["xy"][:, 0] = 10000.0
  frames["heading"][:, 0] = 3.0
  score, skipped = posterior_nll(
    estimator,
    frames,
    anchor,
    _heading_rows(valid, len(starts)),
    0,
    estimator.measurement_config.standard_deviations(29, dtype=frames["xy"].dtype),
    None,
  )
  assert skipped == 0
  torch.testing.assert_close(score, expected, atol=2e-5, rtol=2e-5)


def test_compact_replay_rejects_matching_collector_offsets_changed_after_collection():
  loop = v8_training(version="v9")
  loop.refresh_collection()
  runner = loop.runner
  runner.step()
  cache = runner.replay_buffer.posterior_cache
  saved_offsets = cache.default_joint_pos.clone()
  runner.posterior_provider.estimator.default_joint_pos.add_(1)
  runner._representation._default_joint_pos.add_(1)
  with pytest.raises(ValueError, match="differs from compact replay"):
    runner.step()
  assert runner.replay_buffer.insert_count == 1
  torch.testing.assert_close(cache.default_joint_pos, saved_offsets)
  with pytest.raises(ValueError, match="Cannot change compact replay calibration"):
    runner.configure_belief_filter()


@pytest.mark.parametrize("compact", [True, False])
@pytest.mark.parametrize("version", ["v8", "v9"])
def test_replay_with_recorded_stds_recovers_online_posterior(compact, version):
  loop = v8_training(buffer_size=8, version=version, store_compact_cov=compact)
  runner = loop.runner
  runner.cfg.heading_rate_hz = (50, 50)
  runner.cfg.xy_std = (0.01, 0.09)
  runner.cfg.heading_std = (0.02, 0.20)
  runner.collection_observations = CollectionObservations(runner.cfg, "cpu", 7)
  loop.refresh_collection()
  online = []
  for _ in range(4):
    runner.step()
    online.append(runner.posterior_provider.state.belief.index([0]))
  replay = runner.replay_buffer
  prior, frames = replay.episode_prefix(runner._episode_id[0].item(), 3)
  estimator = runner.posterior_provider.estimator
  belief = prior.index(None)
  assert frames["heading_std"].unique().numel() == 4
  for t, expected in enumerate(online):
    if t:
      belief = estimator.predict(
        belief, frames["action"][t - 1 : t], frames["sim_ctx"][t - 1 : t]
      )
    belief = estimator.correct(belief, frames["actor_obs"][t : t + 1, :64])
    belief = fuse_recorded_packet(estimator, belief, frames, slice(t, t + 1), None)
    torch.testing.assert_close(belief.mean.to_full(), expected.mean.to_full())
    torch.testing.assert_close(belief.covariance, expected.covariance)
    # Compact anchors retain the exact root marginal at storage precision.
    _, anchor = replay.covariance_windows(torch.tensor([[0, t]]), 0)
    torch.testing.assert_close(anchor.mean.position, expected.mean.position)
    torch.testing.assert_close(
      anchor.covariance[:, :9, :9], expected.covariance[:, :9, :9]
    )
