from dataclasses import asdict, replace
from unittest.mock import patch

import numpy as np
import pytest
import torch

from supermimic.scripts.eval_eit_tracking_v8 import FREQUENCIES, frequency_manifest
from supermimic.validation.config import atomic_json, digest
from supermimic.validation.nominal import (
  FRAME_COLUMNS,
  Scenario,
  save_episode,
  scenario_groups,
)
from supermimic.validation.tracking_v8 import ROUTES, HeadingObservations
from supermimic.validation.tracking_v8_report import frequency_report, verify_pilot
from tests.test_estimator_belief_filter import _fixture


def test_heading_frequency_noise_and_batch_pairing():
  scenarios = [("motion-a", 1), ("motion-b", 2)]
  reference = HeadingObservations(scenarios, 201, 5, 0.02, "cpu")
  for hz in FREQUENCIES:
    short = HeadingObservations(scenarios[::-1], 101, hz, 0.02, "cpu")
    torch.testing.assert_close(short.noise.flip(1), reference.noise[:101])
    torch.testing.assert_close(short.gt_noise.flip(1), reference.gt_noise[:101])
    assert (short.valid[:100].sum(0) == int(2 * hz)).all()
    if hz > 0:
      hits = torch.where(short.valid[:, 0])[0]
      assert (hits.diff() == round(50 / hz)).all()
  phases = HeadingObservations([("motion", s) for s in range(100)], 1, 5, 0.02, "cpu")
  assert phases.valid.any() and not phases.valid.all()


def test_packet_correction_updates_only_receiving_live_rows():
  estimator, prior, _, _ = _fixture(batch=3, dtype=torch.float64)
  packets = HeadingObservations([("motion", 1), ("motion", 2)], 1, 5, 0.02, "cpu")
  packets.valid[0] = torch.tensor([True, False])
  applied = torch.zeros(3, dtype=torch.bool)
  with patch.object(
    estimator, "correct_heading_kernel", wraps=estimator.correct_heading_kernel
  ) as correct:
    result, bad = packets.correct(
      estimator,
      prior,
      applied.clone(),
      prior.mean,
      torch.tensor([True, True, False]),
      0,
      torch.tensor([0, 1, 0]),
      applied,
    )
  correct.assert_called_once()
  assert applied.tolist() == [True, False, False] and not bad.any()
  torch.testing.assert_close(result.covariance_sqrt[1:], prior.covariance_sqrt[1:])
  assert not torch.equal(result.covariance_sqrt[0], prior.covariance_sqrt[0])


@pytest.mark.parametrize("xy_std", [None, [0.01, 0.09]])
def test_scheduled_batches_preserve_failed_rows_and_skip_empty_frames(xy_std):
  estimator, prior, _, _ = _fixture(batch=4, dtype=torch.float64)
  tape = HeadingObservations([("a", 1), ("b", 2)], 2, 5, 0.02, "cpu", xy_std=xy_std)
  tape.valid[:] = torch.tensor([[False, False], [False, True]])
  noise_ids = torch.tensor([1, 0, 1, 1])
  empty, rows = tape.scheduled_rows(noise_ids)
  assert not empty.numel() and rows.tolist() == [0, 2, 3]
  lower = prior.covariance_sqrt.clone()
  lower[2].fill_(float("nan"))
  prior = replace(prior, covariance_sqrt=lower)
  bad = torch.tensor([False, False, True, False])
  active = torch.tensor([True, True, True, False])
  applied = torch.zeros_like(bad)
  result, _ = tape.correct(
    estimator, prior, bad, prior.mean, active, 0, noise_ids, scheduled_rows=empty
  )
  assert result is prior
  result, bad = tape.correct(
    estimator,
    prior,
    bad,
    prior.mean,
    active,
    1,
    noise_ids,
    applied,
    scheduled_rows=rows,
  )
  assert applied.tolist() == [True, False, False, False]
  assert bad.tolist() == [False, False, True, False]
  torch.testing.assert_close(result.mean.to_full()[1:], prior.mean.to_full()[1:])
  torch.testing.assert_close(result.covariance_sqrt[1:], lower[1:], equal_nan=True)


def test_planar_pilot_availability_before_fusion_and_with_undefined_yaw():
  estimator, belief, _, _ = _fixture(batch=4, dtype=torch.float64)
  packets = HeadingObservations([("clip", 1)], 1, 50, 0.02, "cpu", xy_std=0.05)
  noise_ids = torch.zeros(4, dtype=torch.long)
  rotation = belief.mean.rotation.clone()
  rotation[0] = rotation.new_tensor([[0, 0, 1], [0, 1, 0], [-1, 0, 0]])
  mean = replace(belief.mean, rotation=rotation)
  truth_rotation = belief.mean.rotation.clone()
  truth_rotation[1] = rotation[0]
  truth = replace(belief.mean, rotation=truth_rotation)
  live = torch.tensor([True, True, True, False])
  available = packets.planar_availability(truth, mean, live, 0, noise_ids)
  assert available.tolist() == [
    [True, False],
    [True, False],
    [True, True],
    [False, False],
  ]
  xy = torch.zeros_like(live)
  yaw = torch.zeros_like(live)
  packets.correct(
    estimator,
    replace(belief, mean=mean),
    torch.zeros_like(live),
    truth,
    live,
    0,
    noise_ids,
    yaw,
    xy,
  )
  assert torch.equal(torch.stack((xy, yaw), -1), available)


def test_planar_pilot_rejects_dropped_components_and_accepts_legacy_complete_audits(
  tmp_path,
):
  scenario = Scenario("clip", 7, "Belief-in-Loop")
  count = 8
  manifest = {
    "motions": [{"name": "clip", "sha256": "1" * 64}],
    "heading_hz": 50,
    "xy_std": 0.05,
  }
  atomic_json(tmp_path / "timing.json", {"dt": 0.02})
  path = scenario.path(tmp_path / "controls")
  path.parent.mkdir(parents=True)
  all_frames = np.ones(count, dtype=bool)
  audit = dict(
    actions=np.zeros((count, 29)),
    noise=np.zeros((count, 64)),
    xy_applied=all_frames.copy(),
    heading_applied=all_frames.copy(),
  )

  def verify():
    np.savez(path, **audit)
    return verify_pilot(
      tmp_path, manifest, [dict(asdict(scenario), executed=count)], {}
    )

  assert verify() == count
  audit["heading_applied"][0] = False
  with pytest.raises(ValueError, match="Missing heading_available"):
    verify()
  audit.update(
    heading_available=audit["heading_applied"].copy(), xy_available=all_frames
  )
  assert verify() == count
  for name in ("xy_applied", "heading_applied"):
    original = audit[name]
    audit[name] = np.zeros(count, dtype=bool)
    with pytest.raises(ValueError, match="fusion disagrees"):
      verify()
    audit[name] = original
  manifest["heading_hz"] = 0
  with pytest.raises(ValueError, match="fusion disagrees"):
    verify()


@pytest.mark.parametrize("rates", [FREQUENCIES, (7.5,), (0,), (1.25, 4.5)])
def test_frequency_report_reuses_gt_and_requires_complete_study(tmp_path, rates):
  import csv

  base = dict(
    frequencies=rates,
    routes=ROUTES,
    pilot=False,
    seeds=[1, 2],
    motions=[dict(name="clip", steps=3)],
    bootstrap_seed=1,
    bootstrap_samples=20,
  )
  base["identity"] = digest(base)
  atomic_json(tmp_path / "manifest.json", base)
  for hz in rates:
    manifest = frequency_manifest(base, hz)
    assert ("GT" in manifest["routes"]) == (hz == rates[0])
    dest = tmp_path / f"{hz:g}Hz"
    atomic_json(dest / "manifest.json", manifest)
    for group in scenario_groups(manifest):
      for s in group:
        save_episode(
          s.path(dest),
          manifest["identity"],
          "success",
          3,
          np.ones((3, len(FRAME_COLUMNS)), dtype=np.float32),
          [],
        )
  frequency_report(tmp_path)
  with (tmp_path / "tracking.csv").open() as f:
    rows = list(csv.DictReader(f))
  assert len(rows) == 4 * len(rates)
  assert all(
    float(r["trajectory_source_hz"]) == rates[0] for r in rows if r["mode"] == "GT"
  )
  assert len((tmp_path / "episodes.csv").read_text().splitlines()) == 3 + 6 * len(rates)
  s.path(dest).unlink()
  with pytest.raises(ValueError, match="Incomplete study"):
    frequency_report(tmp_path)


def test_four_routes_use_their_own_state_and_gt_actor_condition():
  from dataclasses import replace
  from types import SimpleNamespace

  from supermimic.estimator_inputs import (
    EITInputConfig,
    ReferenceWindow,
    perturb_gt_state,
  )
  from supermimic.local_control import LocalReference, root_tracking_error
  from supermimic.validation.tracking_v8 import TrackingV8Runtime

  _, belief, _, _ = _fixture(batch=4, dtype=torch.float64)
  truth = replace(belief.mean, position=belief.mean.position + 1.0)
  sensor = torch.zeros(4, 93, dtype=torch.float64)
  ref = ReferenceWindow(
    joint_pos=truth.joint_pos[:, None],
    joint_vel=truth.joint_vel[:, None],
    rotation=truth.rotation[:, None],
    position=truth.position[:, None],
    velocity=truth.world_velocity[:, None],
    local=LocalReference(
      sensor.new_zeros(4, 730), sensor.new_zeros(4, 68), truth.joint_pos
    ),
  )
  runner = object.__new__(TrackingV8Runtime)
  runner.inputs = {
    name: EITInputConfig(group=name, policy_version="v8", mode="eval")
    for name in ("gt", "mean", "belief")
  }
  runner.gt_frame_config = replace(runner.inputs["gt"], mode="train")
  runner.gt_noise = sensor.new_full((1, 1, 9), 0.2)
  runner.encoding = None
  runner.wms = {
    "mean": SimpleNamespace(
      representation=SimpleNamespace(reference_window=lambda *a: ref)
    )
  }
  runner.cmd = SimpleNamespace(time_steps=None, reference_alignment=None)
  runner.motion = None
  mean = belief.index(slice(1, 3))
  mean.mean.position[1] += 3.0
  modes = {mode: slice(i, i + 1) for i, mode in enumerate(ROUTES)}
  frame, goal, condition = runner.actor_inputs(
    sensor,
    truth,
    modes,
    [("mean", slice(1, 3)), ("belief", slice(3, 4))],
    {"mean": mean, "belief": belief.index(slice(3, 4))},
    np.ones(4, dtype=bool),
    torch.zeros(4, dtype=torch.long),
    0,
  )
  gt = perturb_gt_state(
    truth.index(slice(0, 1)), runner.gt_noise[0], runner.gt_frame_config
  )
  estimated = root_tracking_error(
    belief.mean, truth.rotation, truth.position, truth.world_velocity
  )
  native = root_tracking_error(
    gt, truth.rotation[:1], truth.position[:1], truth.world_velocity[:1]
  )
  torch.testing.assert_close(frame[:, :93], sensor)
  torch.testing.assert_close(frame[0, 93:], native[0])
  torch.testing.assert_close(frame[1:, 93:], estimated[1:])
  torch.testing.assert_close(goal, ref.local.goal)
  assert (
    condition[:3, :45].count_nonzero() == 0 and condition[3, :45].count_nonzero() > 0
  )
  torch.testing.assert_close(condition[:, -29:], truth.joint_pos)


@pytest.mark.parametrize(
  ("condition", "prior", "sensor"),
  [(None, 1, 1), ("prior-2", 2, 1), ("sensor-4", 1, 4)],
)
def test_cli_default_and_opt_in_noise_scans(
  monkeypatch, tmp_path, condition, prior, sensor
):
  import sys

  from supermimic.scripts import eval_eit_tracking_v8 as cli

  motion = tmp_path / "motion.npz"
  np.savez(motion, joint_pos=np.zeros((40, 29)))
  config = tmp_path / "study.toml"
  config.write_text(
    '[checkpoints]\ngt="gt.pt"\nmean="mean.pt"\nbelief="belief.pt"\n'
    '[execution]\ndevice="cpu"\nnum_envs=8\n'
    '[study]\nmotion_files=["motion.npz"]\nseeds=[2718]\noutput="."\n'
    + ("external_measurement_hz = [7.5, 1]" if condition else "")
  )
  monkeypatch.setattr(
    cli,
    "load_checkpoints",
    lambda paths, device, study: (
      {},
      {},
      {"heading_std": cli.study_noise(study)["heading_std"]},
    ),
  )
  manifests = []
  monkeypatch.setattr(
    cli, "run", lambda args, clips, manifest, *a: manifests.append(manifest)
  )
  monkeypatch.setattr(cli, "frequency_report", lambda folder: None)
  args = ["eval_eit_tracking_v8", "run", "--config", str(config)]
  if condition:
    args.extend(["--condition", condition])
  monkeypatch.setattr(sys, "argv", args)
  cli.main()
  assert [m["heading_hz"] for m in manifests] == (
    [1, 7.5] if condition else list(FREQUENCIES)
  )
  assert all(
    (m["kappa_b"], m["kappa_o"], m["heading_std"]) == (prior, sensor, [0.08])
    for m in manifests
  )
  assert {p.name for p in (tmp_path / "full").iterdir()} == {condition or "nominal"}


@pytest.mark.parametrize("rates", [[], [1, 1.0], -1, 51, float("nan"), True])
def test_study_rejects_invalid_frequencies(rates):
  from supermimic.measurement_frequency import study_frequencies

  with pytest.raises(ValueError, match="external_measurement_hz"):
    study_frequencies(rates)


def test_configured_fractional_packet_cadence():
  from supermimic.measurement_frequency import study_frequencies

  rates = study_frequencies([7.5, 0, 50.0])
  assert rates == [0, 7.5, 50]
  for hz in rates:
    observations = HeadingObservations(
      [("motion", 1)], 200, hz, 0.02, "cpu", xy_std=0.05
    )
    assert observations.valid.sum() == 4 * hz
