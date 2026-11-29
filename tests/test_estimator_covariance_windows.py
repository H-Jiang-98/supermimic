"""v8 covariance sweep scheduling, anchored filtering and optimizer parity."""

import math
import tomllib
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import pytest
import torch

from supermimic.estimator_inputs import GaussianMeasurementConfig
from supermimic.learners.covariance_windows import (
  _heading_rows,
  covariance_phase,
  posterior_nll,
)
from supermimic.posterior_replay import pack_mean
from supermimic.runners.eit_training import saved_loop_config
from supermimic.scripts.launch_eit import plan
from supermimic.utils.lie_state import LieState
from supermimic.validation.metrics import posterior_values
from tests.test_estimator_v8 import v8_training


def collected(weight=1, stride=1):
  loop = v8_training(buffer_size=8)
  loop.cfg = replace(
    loop.cfg,
    lambda_nll=weight,
    cov_num_windows=3,
    cov_horizon=2,
    cov_validation_horizon=2,
    cov_validation_windows=2,
  )
  replay = loop.runner.replay_buffer
  replay.enable_posterior_cache(stride, loop.runner.cfg.history_length)
  for _ in range(5):
    loop.run_step()
  return loop


def test_policy_validates_start_once_across_samples_and_microbatches():
  loop = collected()
  policy, env = loop.policy, loop.runner.wm_env
  policy.cfg = replace(policy.cfg, num_samples=2, microbatch_size=1)
  with env.readonly_policy_motion():
    starts = policy.sample_starts()
    with patch.object(
      env, "validate_policy_start", wraps=env.validate_policy_start
    ) as validate:
      policy.update_from(starts, *policy.draw_noises(starts))
    validate.assert_called_once_with(starts)


def test_lambda_launch_and_compatibility(tmp_path):
  config = tomllib.loads(Path("train_eit_v8.toml").read_text())
  # Give this scheduling test a fixed sweep independent of the active experiment.
  method = dict(gpus=[0], seeds=[2027], residual_actor=True)
  config["methods"] = {
    "gt": method,
    "mean": [dict(method, lambda_NLL=w) for w in (0, 1)],
    "belief": [dict(method, lambda_NLL=w) for w in (0, 1)],
  }

  def commands():
    _, _, (init, training) = plan(config, tmp_path)
    assert sum(map(len, init.values())) == 1
    return [cmd for queue in training.values() for cmd in queue]

  assert len(commands()) == 5
  base = config["methods"]["mean"][0]
  config["methods"]["mean"].append(dict(base, lambda_NLL=0.125))
  assert any(
    cmd[-1].endswith("mean-residual-lambda-0.125") and "--lambda-nll=0.125" in cmd
    for cmd in commands()
  )
  config["methods"]["mean"].append(dict(base, lambda_NLL=0.0))
  with pytest.raises(ValueError, match="Duplicate"):
    commands()


def test_zero_samples_independent_pairs_and_restores_budget():
  loop = collected(0)
  fit, replay = loop.learner, loop.runner.replay_buffer
  cfg = replace(loop.cfg, cov_horizon=16, cov_validation_horizon=11)
  with (
    patch.object(replay, "covariance_window_starts", side_effect=AssertionError),
    patch.object(replay, "covariance_windows", side_effect=AssertionError),
  ):
    train, valid = fit.fit(
      replay, [1], [0], replay.retained_frames()[:0], 1, covariance_sweep=cfg
    )
  assert train["cov_pair_draws"] == 48 and valid["cov_pair_draws"] == 22
  assert train["cov_updates"] == 1
  for logs in (train, valid):
    assert logs["cov_window_draws"] == 0 and "Loss/posterior_rpv9_nll" not in logs
  assert (
    saved_loop_config(
      {
        "loop_config": {
          "validation_batch_size": 2,
          "validation_stride": 2,
          "posterior_save_stride": 1,
        }
      }
    )["lambda_nll"]
    is None
  )


def test_jacobian_comparison_launch(tmp_path):
  config = tomllib.loads(Path("train_test_Jacobian.toml").read_text())
  source = tmp_path / "seed2027.pt"
  source.touch()
  config["paths"]["initialization_file"] = str(source)
  _, _, (init, training) = plan(config, tmp_path)
  jobs = [job for queue in training.values() for job in queue]
  assert not init
  assert all(job[job.index("--initialization") + 1] == str(source) for job in jobs)
  assert len({job[-1] for job in jobs}) == 3
  for job, (cov, policy) in zip(
    jobs, [(False, False), (False, True), (True, False)], strict=True
  ):
    assert "--lambda-nll=1.0" in job
    variant = f"belief-residual-lambda-1-covjac-{'on' if cov else 'off'}-policyjac-{'on' if policy else 'off'}"
    assert Path(job[job.index("--output") + 1]).name == variant
    for enabled, flag in (
      (cov, "cov-fit-transition-jacobian-grad"),
      (policy, "policy-transition-jacobian-grad"),
    ):
      assert ("--" + flag in job) == enabled
      assert ("--no-" + flag in job) != enabled


def test_covariance_jacobian_switch_preserves_scores_and_noise_head_gradients():
  outputs = []
  for enabled in (True, False):
    loop = collected()
    fit, replay = loop.learner, loop.runner.replay_buffer
    est = loop.runner.posterior_provider.estimator
    cfg = replace(
      loop.cfg, cov_microbatch_size=3, cov_fit_transition_jacobian_grad=enabled
    )
    with patch.object(est, "_propagate", wraps=est._propagate) as propagate:
      logs = covariance_phase(
        fit,
        replay,
        replay.covariance_window_starts([1], 2),
        cfg,
        est,
        loop.runner.cfg.heading_std,
        training=True,
      )
    # The replay anchor is detached. At step two the corrected mean depends on Q.
    assert [call.args[0].requires_grad for call in propagate.call_args_list] == [
      False,
      enabled,
    ]
    gradients = torch.cat([p.grad.flatten() for p in fit.noise_head.parameters()])
    assert torch.isfinite(gradients).all() and gradients.norm() > 0
    outputs.append((logs, gradients))
  assert outputs[0][0] == pytest.approx(outputs[1][0])
  assert not torch.equal(outputs[0][1], outputs[1][1])


@pytest.mark.parametrize("version", ["v8", "v9"])
@pytest.mark.parametrize("compact", [True, False])
def test_policy_and_covariance_window_restore_the_same_anchor(compact, version):
  loop = v8_training(buffer_size=4, version=version, store_compact_cov=compact)
  runner = loop.runner
  replay = runner.replay_buffer
  replay.enable_posterior_cache(2, runner.cfg.history_length, store_compact_cov=compact)
  # Give each observed channel a distinct noise level and a nonzero joint offset.
  noise = GaussianMeasurementConfig(
    angular_velocity_std=0.13, joint_position_std=0.02, joint_velocity_std=0.37
  )
  joint_offset = torch.linspace(-0.4, 0.4, 29, dtype=torch.float64)
  runner._representation._default_joint_pos = joint_offset
  runner._representation.configure_estimator_measurement(noise)
  runner.cfg.estimator_inputs = replace(
    runner.cfg.estimator_inputs, measurement_noise=noise
  )
  runner.wm_env.estimator_input_config = runner.cfg.estimator_inputs
  loop.refresh_collection()
  for _ in range(5):
    runner.step()
  source = runner.posterior_provider.state.belief.detach().clone()
  runner.step()
  # t=4 now occupies main slot 0. Give its recorded sensors distinct values
  # from truth and from both neighbouring frames, independently for each row.
  sensors = replay._storage["actor_obs"][:, 0, 3:64]
  sensors.add_(torch.arange(1, 123, dtype=sensors.dtype).reshape_as(sensors) * 0.01)
  # Read duplicate and reordered environments.
  rows = torch.tensor([1, 0, 1])
  times = torch.full_like(rows, 4)
  starts = torch.stack((rows, torch.zeros_like(rows)), -1)
  frames, anchor = replay.covariance_windows(starts, 1)
  policy = runner.wm_env.prepare_policy_starts(rows, times).belief
  assert torch.equal(pack_mean(policy.mean), pack_mean(anchor.mean))
  assert torch.equal(policy.covariance_sqrt, anchor.covariance_sqrt)
  expected = source.index(rows)
  saved_mean = pack_mean(expected.mean.to(torch.float32).to(torch.float64))
  saved_factor = expected.covariance_sqrt.float().double()
  cache = replay.posterior_cache
  assert cache.storage["posterior_mean"].shape == (2, 2, 15 if compact else 76)
  assert cache.storage["posterior_sqrt_tril"].shape == (2, 2, 45 if compact else 2485)
  if compact:
    obs = frames["actor_obs"][:, 0]
    assert torch.equal(pack_mean(anchor.mean)[:, :15], saved_mean[:, :15])
    assert torch.equal(anchor.mean.omega, obs[:, 3:6])
    assert torch.equal(anchor.mean.joint_pos, obs[:, 6:35] + joint_offset)
    assert torch.equal(anchor.mean.joint_vel, obs[:, 35:64])
    factor = torch.zeros_like(saved_factor)
    factor[:, :9, :9] = saved_factor[:, :9, :9]
    factor.diagonal(dim1=-2, dim2=-1)[:, 9:] = noise.standard_deviations(
      29, dtype=obs.dtype
    )[3:]
    assert torch.equal(anchor.covariance_sqrt, factor)
    assert saved_factor[:, 9:, :9].count_nonzero() > 0
  else:
    assert torch.equal(pack_mean(anchor.mean), saved_mean)
    assert torch.equal(anchor.covariance_sqrt, saved_factor)


def test_rpv9_score_matches_filter_with_sparse_heading():
  loop = collected(stride=2)
  replay = loop.runner.replay_buffer
  est = loop.runner.posterior_provider.estimator
  starts = replay.covariance_window_starts([1], 1)
  assert starts.tolist() == [[1, 0], [1, 2]]
  frames, anchor = replay.covariance_windows(starts, 1)
  frames["heading_valid"][:, 1] = torch.tensor([True, False])
  frames["heading"][:, 1] = torch.tensor([0.74, float("nan")])
  # The cached start already incorporated its own observation.
  frames["actor_obs"][:, 0] = float("nan")
  measurement, std = frames["actor_obs"][:, 1, :64], loop.runner.cfg.heading_std
  truth = LieState.from_full(frames["state"][:, 1])
  with torch.no_grad():
    expected = est.predict_correct(
      anchor, frames["action"][:, 0], frames["sim_ctx"][:, 0], measurement
    )
    ids = torch.tensor([0])
    expected = expected.index_copy(
      ids, est.correct_heading(expected.index(ids), frames["heading"][ids, 1], std)
    )
    reference = posterior_values(expected, truth)[:, 3].mean()
    actual, skipped = posterior_nll(
      est,
      frames,
      anchor,
      _heading_rows(frames["heading_valid"][:, 1:], 2),
      0,
      est.measurement_config.standard_deviations(29, dtype=measurement.dtype),
      measurement.new_tensor([std]),
    )
  torch.testing.assert_close(actual, reference)
  assert skipped == 0


def test_tail_microbatch_matches_single_batch_and_gradients():
  outputs = []
  for micro in (3, 2):
    loop = collected()
    fit, replay = loop.learner, loop.runner.replay_buffer
    est = loop.runner.posterior_provider.estimator
    cfg = replace(loop.cfg, cov_microbatch_size=micro)
    logs = covariance_phase(
      fit,
      replay,
      replay.covariance_window_starts([1], 2),
      cfg,
      est,
      loop.runner.cfg.heading_std,
      training=True,
    )
    outputs.append(
      (
        logs,
        [(p.detach().clone(), p.grad.clone()) for p in fit.noise_head.parameters()],
      )
    )
    assert fit.cov_steps == 1
    assert all(p.grad is None for p in fit.dynamics.mlp.parameters())
  for key in outputs[0][0]:
    assert outputs[0][0][key] == pytest.approx(outputs[1][0][key], rel=1e-10, abs=1e-10)
  for left, right in zip(outputs[0][1], outputs[1][1], strict=True):
    torch.testing.assert_close(left, right, rtol=1e-8, atol=1e-9)


@pytest.mark.parametrize("weight", [0, 0.25])
def test_checkpoint_resume_variant(weight, tmp_path):
  loop = collected(weight)
  from supermimic.runners.supermimic_runner import Ratio

  loop.should_train = Ratio(1)
  loop.cfg = replace(
    loop.cfg, cov_num_windows=2, cov_fit_transition_jacobian_grad=False
  )
  loop.policy.cfg = replace(loop.policy.cfg, policy_transition_jacobian_grad=False)
  row = loop.run_step()
  assert row["updates"][-1]["train"]["cov_updates"] == 1
  from supermimic.runners.eit_resume_reference import (
    build_live_reference,
    compare_reference_update,
  )

  checkpoint = tmp_path / "training.pt"
  loop.save(checkpoint)
  state = torch.load(checkpoint, weights_only=True)
  reference = build_live_reference(loop, checkpoint, state)
  restored = v8_training(buffer_size=8)
  restored.cfg = loop.cfg
  restored.policy.cfg = loop.policy.cfg
  restored.should_train = Ratio(1)
  restored.load_state_dict(state)
  assert restored.learner.cov_steps == loop.learner.cov_steps
  assert restored.cfg.lambda_nll == weight
  compare_reference_update(restored, reference)
  metric = row["updates"][-1]["validation"]
  assert math.isfinite(metric["Loss/process_nll"])
  assert ("Loss/posterior_rpv9_nll" in metric) == (weight > 0)


def test_resume_before_jacobian_switches(tmp_path):
  from supermimic.runners.eit_resume_reference import (
    build_live_reference,
    compare_reference_update,
  )
  from supermimic.runners.supermimic_runner import Ratio

  loop = collected()
  loop.should_train = Ratio(1)
  loop.run_step()
  checkpoint = tmp_path / "training.pt"
  loop.save(checkpoint)
  state = loop.state_dict()
  reference = build_live_reference(loop, checkpoint, state)
  del state["loop_config"]["cov_fit_transition_jacobian_grad"]
  del state["loop_config"]["max_episode_steps"]
  del state["policy_config"]["policy_transition_jacobian_grad"]
  del state["policy"]["config"]["policy_transition_jacobian_grad"]
  del reference["expected_policy"]["policy"]["config"][
    "policy_transition_jacobian_grad"
  ]
  restored = v8_training(buffer_size=8)
  restored.should_train = Ratio(1)
  restored.cfg = type(loop.cfg)(**saved_loop_config(state))
  restored.load_state_dict(state)
  assert restored.cfg.cov_fit_transition_jacobian_grad
  assert restored.cfg.max_episode_steps == 500
  assert restored.policy.cfg.policy_transition_jacobian_grad
  compare_reference_update(restored, reference)


def test_training_progresses_without_held_out_covariance_windows():
  from supermimic.runners.supermimic_runner import Ratio

  loop = collected()
  loop.cfg = replace(loop.cfg, cov_validation_horizon=7)
  loop.should_train = Ratio(1)
  saved_rng = loop.learner.generators["cov_validation"].get_state().clone()
  update = loop.run_step()["updates"][0]
  assert all(
    update["budget"][name] > 0
    for name in (
      "actor_updates",
      "critic_updates",
      "mean_updates",
      "covariance_updates",
    )
  )
  valid = update["validation"]
  assert valid["mean_windows"] > 0 and math.isfinite(valid["Loss/state"])
  assert (
    valid["available_cov_windows"]
    == valid["cov_pair_draws"]
    == valid["cov_window_draws"]
    == 0
  )
  assert "Loss/posterior_rpv9_nll" not in valid and "Loss/process_nll" not in valid
  assert torch.equal(saved_rng, loop.learner.generators["cov_validation"].get_state())
  loop.cfg = replace(loop.cfg, cov_validation_horizon=2)
  assert math.isfinite(
    loop.run_step()["updates"][0]["validation"]["Loss/posterior_rpv9_nll"]
  )


@pytest.mark.parametrize("weight", [None, 0])
def test_pair_validation_empty(weight):
  loop = collected(0)
  replay = loop.runner.replay_buffer
  train, valid = loop.learner.fit(
    replay,
    [1],
    [],
    replay.retained_frames()[:0],
    1,
    covariance_sweep=loop.cfg if weight == 0 else None,
  )
  assert train["cov_updates"] > 0
  assert valid["cov_pairs"] == valid["cov_pair_draws"] == 0
  assert "Loss/process_nll" not in valid


@pytest.mark.parametrize("horizons", [(2, 2), (2, 3)])
def test_split_starts_enumerate_each_width_once(horizons):
  from supermimic.replay_buffer import _ReplayRound

  loop = collected(stride=2)
  replay = loop.runner.replay_buffer
  width = loop.learner.mean_cfg.window_frames
  original = _ReplayRound.window_starts
  with patch.object(
    _ReplayRound, "window_starts", autospec=True, side_effect=original
  ) as enumerate_starts:
    starts = replay.model_fit_starts([1], [0], width, cov_horizons=horizons)
  calls = [args.args[1:] for args in enumerate_starts.call_args_list]
  assert sorted(c[0] for c in calls) == sorted(
    {width, horizons[0] + 1, horizons[1] + 1}
  )
  assert all(c[1:] == ([1], [0]) for c in calls)
  for index, group in enumerate(([1], [0])):
    assert torch.equal(starts[index], replay.model_window_starts(group, width))
    assert torch.equal(
      starts[index + 2], replay.covariance_window_starts(group, horizons[index])
    )


@pytest.mark.parametrize("weight", [0, 1])
def test_replay_gathers_in_chunks_with_one_optimizer_step(weight):
  loop = collected(weight)
  learner, replay = loop.learner, loop.runner.replay_buffer
  learner.cov_cfg = replace(learner.cov_cfg, batch_size=2)
  cfg = replace(loop.cfg, cov_microbatch_size=2)
  starts = (
    replay.covariance_window_starts([1], cfg.cov_horizon)
    if weight
    else replay.model_window_starts([1], 2)
  )
  method = "covariance_windows" if weight else "model_windows"
  with patch.object(replay, method, wraps=getattr(replay, method)) as gather:
    logs = covariance_phase(
      learner,
      replay,
      starts,
      cfg,
      loop.runner.posterior_provider.estimator,
      loop.runner.cfg.heading_std,
      training=True,
    )
  assert [len(call.args[0]) for call in gather.call_args_list] == (
    [2, 1] if weight else [2, 2, 2]
  )
  assert logs["cov_pair_draws"] == 6 and learner.cov_steps == 1


def test_bad_replay_packet_skips_only_one_correction():
  loop = collected()
  replay, estimator = (
    loop.runner.replay_buffer,
    loop.runner.posterior_provider.estimator,
  )
  starts = replay.covariance_window_starts([1], 2)[:1]
  frames, anchor = replay.covariance_windows(starts, 2)
  frames["heading"][:, 1:] = frames["state"].new_tensor([float("nan"), 0.7])
  frames["heading_valid"][:, 1:] = True

  def score():
    return posterior_nll(
      estimator,
      frames,
      anchor,
      _heading_rows(frames["heading_valid"][:, 1:], 1),
      0,
      estimator.measurement_config.standard_deviations(29, dtype=frames["state"].dtype),
      frames["state"].new_tensor([0.05]),
    )

  actual, skipped = score()
  frames["heading_valid"][:, 1] = False
  reference, expected_skipped = score()
  assert skipped == 1 and expected_skipped == 0
  torch.testing.assert_close(actual, reference, rtol=0, atol=0)
  assert torch.isfinite(actual)
