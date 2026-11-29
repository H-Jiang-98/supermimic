"""External sensing contracts shared by training, replay and paired evaluation."""

import tomllib
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from supermimic.belief_provider import BeliefProvider, FixedBeliefPrior
from supermimic.collection_observations import (
  CollectionObservations,
  fuse_recorded_packet,
)
from supermimic.measurement_frequency import (
  study_noise,
  training_frequency_range,
)
from supermimic.runners.eit_inference import evaluation_config
from supermimic.runners.run_config import load_runner_cfg
from supermimic.scripts import batch_eval_eit
from supermimic.scripts.launch_eit import _training_args
from supermimic.validation.tracking_v8 import HeadingObservations
from tests.test_estimator_belief_filter import _fixture
from tests.test_estimator_belief_provider import setup_provider
from tests.test_estimator_v8 import v8_training

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA host-read regression")
@pytest.mark.parametrize("version", ["v8", "v9"])
def test_packet_path_adds_no_per_frame_host_reads(version):
  base, prior, measurement, action, context = setup_provider(4)
  estimator = base.estimator
  estimator.dynamics.cuda()
  estimator.default_joint_pos = estimator.default_joint_pos.cuda()
  prior = prior.to("cuda")
  provider = BeliefProvider(estimator, FixedBeliefPrior(prior), incremental=True)
  args = dict(
    measurement=measurement.cuda(),
    previous_action=action.cuda(),
    context=context.cuda(),
    reset_mask=torch.ones(4, device="cuda", dtype=torch.bool),
  )
  provider.commit(provider.prepare(**args))
  args["reset_mask"].zero_()
  ids = torch.arange(4, device="cuda")
  cfg = SimpleNamespace(
    heading_rate_hz=(50, 50),
    heading_dropout_probability=0,
    heading_std=[0.02, 0.2],
    xy_std=[0.01, 0.09],
    estimator_inputs=SimpleNamespace(policy_version=version),
  )
  source = CollectionObservations(cfg, "cuda", 3)
  tape = HeadingObservations(
    [("a", 3), ("b", 5)],
    1,
    50,
    0.02,
    "cuda",
    heading_std=cfg.heading_std,
    xy_std=cfg.xy_std if version == "v9" else None,
  )
  noise_ids = ids % 2
  (rows,) = tape.scheduled_rows(noise_ids)
  live = ids != 1
  reset = args["reset_mask"]
  yaw_rows = noise_ids == 1
  xy_rows = ~yaw_rows

  def sample_and_fuse():
    frame = source.packet(prior.mean, reset, ids, 0.02)
    frame["heading_valid"] &= yaw_rows
    if version == "v9":
      frame["xy_valid"] &= xy_rows
    fuse_recorded_packet(estimator, prior, frame, slice(None), None)
    tape.correct(
      estimator,
      prior,
      reset.clone(),
      prior.mean,
      live,
      0,
      noise_ids,
      scheduled_rows=rows,
    )
    return frame

  def host_reads(fn):
    fn()
    torch.cuda.synchronize()
    with torch.profiler.profile(
      activities=[
        torch.profiler.ProfilerActivity.CPU,
        torch.profiler.ProfilerActivity.CUDA,
      ]
    ) as prof:
      fn()
    return Counter(
      {
        e.key: e.count
        for e in prof.key_averages()
        if "DtoH" in e.key
        or e.key
        in {
          "aten::item",
          "aten::_local_scalar_dense",
          "aten::nonzero",
          "aten::_assert_async",
          "cudaStreamSynchronize",
        }
      }
    )

  assert not host_reads(sample_and_fuse)
  frame = sample_and_fuse()
  baseline = host_reads(lambda: provider.prepare(**args))
  assert (
    host_reads(lambda: provider.prepare(**args, collection_packet=frame)) == baseline
  )


@pytest.mark.parametrize(
  "file",
  [
    "train_eit_v8",
    "train_eit_v9",
    "train_test_Jacobian",
    "eval_eit_tracking_v8",
    "eval_eit_tracking_v9",
    "eval_eit_posterior_v8",
  ],
)
def test_shipped_packet_defaults(file):
  config = tomllib.loads((ROOT / f"{file}.toml").read_text())
  training = "training" in config
  settings = config["training" if training else "study"]
  assert settings["heading_std"] == ([0.02, 0.20] if training else [0.08])
  if "v9" in file:
    assert settings["xy_std"] == ([0.01, 0.09] if training else [0.05])
  else:
    assert "xy_std" not in settings
  if training:
    args = _training_args(settings)
    start = args.index("--heading-std")
    assert args[start + 1 : start + 3] == ["0.02", "0.2"]


@pytest.mark.parametrize("value", [0.08, [0.08], [0.08, 0.08]])
def test_fixed_syntax_has_one_identity(value):
  assert study_noise({"heading_std": value}) == {
    "xy_std": [0.05],
    "heading_std": [0.08],
  }


@pytest.mark.parametrize(
  "value",
  [
    [],
    [0, 0.05],
    -0.1,
    [0.2, 0.1],
    True,
    "0.1",
    [1, 2, 3],
    [float("nan")],
    [0.1, float("inf")],
  ],
)
def test_ranges_reject_invalid_endpoints(value):
  with pytest.raises(ValueError, match="heading_std"):
    _training_args({"heading_std": value})
  with pytest.raises(ValueError, match="xy_std"):
    study_noise({"xy_std": value})


def test_seeded_episode_and_packet_distributions():
  with pytest.raises(ValueError, match="positive lower bound"):
    training_frequency_range([0, 5])
  config = SimpleNamespace(
    heading_rate_hz=(0.2, 5.0),
    heading_dropout_probability=0,
    heading_std=[0.02, 0.2],
    xy_std=[0.01, 0.09],
    estimator_inputs=SimpleNamespace(policy_version="v9"),
  )
  n = 16384
  source = CollectionObservations(config, "cpu", 17)
  truth = SimpleNamespace(
    position=torch.zeros(n, 3), rotation=torch.eye(3).expand(n, 3, 3)
  )
  reset = torch.ones(n, dtype=torch.bool)
  packet = source.packet(truth, reset, torch.zeros(n), 10.0)
  rates = source.rate.clone()
  q = torch.tensor([0.1, 0.5, 0.9])
  torch.testing.assert_close(rates.quantile(q), 0.2 * 25.0**q, rtol=0.035, atol=0)
  assert packet["heading_valid"].all() and packet["xy_valid"].all()
  draws = [packet["heading_std"], packet["xy_std"]]
  for std, (lo, hi) in zip(draws, [(0.02, 0.2), (0.01, 0.09)], strict=True):
    torch.testing.assert_close(std.quantile(q), lo + (hi - lo) * q, atol=0.002, rtol=0)
  normalized = torch.cat(
    (packet["xy"] / draws[1][:, None], (packet["heading"] / draws[0])[:, None]), -1
  )
  torch.testing.assert_close(normalized.T.cov(), torch.eye(3), atol=0.035, rtol=0)
  assert torch.stack(draws).corrcoef()[0, 1].abs() < 0.025
  reset[1:] = False
  next_packet = source.packet(truth, reset, torch.ones(n), 10.0)
  assert torch.equal(source.rate[1:], rates[1:]) and source.rate[0] != rates[0]
  assert not torch.equal(packet["xy_std"][1:], next_packet["xy_std"][1:])


@pytest.mark.parametrize("version", ["v8", "v9"])
def test_checkpoint_noise_streams_legacy_rates_and_eval_override(version):
  loop = v8_training(version=version)
  runner = loop.runner
  runner.cfg.heading_std = (0.02, 0.2)
  runner.cfg.xy_std = (0.01, 0.09)
  runner.collection_observations = CollectionObservations(runner.cfg, "cpu", 712)
  loop.refresh_collection()
  runner.step()
  saved = loop.state_dict()
  restored = v8_training(version=version)
  cfg = load_runner_cfg({"runner_cfg": saved["runner_config"]})
  restored.runner.cfg = cfg
  restored.runner.collection_observations = CollectionObservations(cfg, "cpu", 1)
  restored.load_state_dict(saved)
  assert cfg.heading_rate_sampling == "log_uniform"
  truth = runner.posterior_provider.state.belief.mean
  args = (truth, torch.ones(2, dtype=torch.bool), torch.zeros(2), 1.0)
  torch.testing.assert_close(
    runner.collection_observations.packet(*args),
    restored.runner.collection_observations.packet(*args),
    rtol=0,
    atol=0,
  )
  default = evaluation_config(saved)
  assert default.heading_std == 0.08 and default.xy_std == 0.05
  varied = evaluation_config(saved, {"heading_std": [0.04, 0.12]})
  assert varied.heading_std == (0.04, 0.12)
  # An unversioned rate distribution used linear interpolation, even from zero.
  legacy = v8_training(version=version)
  old = legacy.state_dict()
  raw = old["runner_config"]
  raw.pop("heading_rate_sampling")
  raw["heading_rate_hz"] = (0, 5)
  cfg = load_runner_cfg({"runner_cfg": raw})
  legacy.runner.cfg = cfg
  source = CollectionObservations(cfg, "cpu", 13)
  legacy.runner.collection_observations = source
  legacy.load_state_dict(old)
  gen = torch.Generator().set_state(old["collection_rng"]["heading"])
  expected = 5 * torch.rand(2, 3, dtype=truth.position.dtype, generator=gen)[:, 0]
  source.packet(*args)
  torch.testing.assert_close(source.rate, expected, rtol=0, atol=0)


@pytest.mark.parametrize(
  "planar,xy,yaw",
  [(False, False, True), (True, True, True), (True, False, True), (True, True, False)],
)
def test_small_packet_std_gives_larger_correction_and_replays_legacy(planar, xy, yaw):
  estimator, prior, _, _ = _fixture(batch=1, dtype=torch.float64)
  prior = prior.index(torch.tensor([0, 0]))
  pos = prior.mean.position
  frame = dict(
    heading=estimator.heading_observation(prior.mean) + 0.2,
    heading_valid=torch.full((2,), yaw),
    heading_std=pos.new_tensor([0.02, 0.20]),
  )
  if planar:
    frame.update(
      xy=pos[:, :2] + 0.2,
      xy_valid=torch.full((2,), xy),
      xy_std=pos.new_tensor([0.01, 0.09]),
    )
  result = fuse_recorded_packet(estimator, prior, frame, slice(None), None)
  if xy:
    gain = (result.mean.position[:, :2] - pos[:, :2]).norm(dim=1)
    assert gain[0] > gain[1]
  if yaw:
    change = estimator.heading_observation(result.mean) - estimator.heading_observation(
      prior.mean
    )
    assert change[0] > change[1]
  legacy = {k: v for k, v in frame.items() if not k.endswith("_std")}
  for i in range(2):
    std = frame["heading_std"][i].item()
    if planar:
      std = (frame["xy_std"][i].item(), frame["xy_std"][i].item(), std)
    fixed = fuse_recorded_packet(
      estimator, prior.index([i]), legacy, slice(i, i + 1), std
    )
    torch.testing.assert_close(fixed.mean.to_full(), result.mean.to_full()[i : i + 1])
    torch.testing.assert_close(fixed.covariance, result.covariance[i : i + 1])


def test_paired_study_variation_reorders_and_cache_keys():
  scenarios = [("a", 12), ("b", 23)]
  bounds = dict(heading_std=[0.02, 0.20], xy_std=[0.01, 0.09])
  full = HeadingObservations(scenarios, 57, 7.5, 0.02, "cpu", **bounds)
  short = HeadingObservations(scenarios[::-1], 31, 7.5, 0.02, "cpu", **bounds)
  for name, (lo, hi) in bounds.items():
    values = getattr(short, name)
    assert values.min() >= lo and values.max() <= hi and values.std() > 0
    torch.testing.assert_close(values.flip(1), getattr(full, name)[:31], rtol=0, atol=0)
  candidate = dict(sha256="x")
  assert batch_eval_eit.task_key(
    candidate, study_noise(bounds)
  ) != batch_eval_eit.task_key(candidate, study_noise({}))
