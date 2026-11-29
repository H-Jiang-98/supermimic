"""Evaluate v8 heading or v9 planar localization at paired, fixed frequencies."""

import argparse
import tomllib
from dataclasses import asdict
from pathlib import Path

from filelock import FileLock

from supermimic.measurement_frequency import study_frequencies, study_noise
from supermimic.runners.eit_inference import evaluation_config, load_hashed_checkpoint
from supermimic.scripts.eval_eit_nominal import run
from supermimic.validation.config import atomic_json, digest
from supermimic.validation.nominal import manifest_for, read_settings
from supermimic.validation.nominal_report import load_manifest
from supermimic.validation.sweep_protocol import CONDITIONS
from supermimic.validation.tracking_v8 import ROUTES
from supermimic.validation.tracking_v8_report import frequency_report

FREQUENCIES = (0, 0.5, 2, 5)
PILOT = ("walk1_subject1.npz", "fallAndGetUp1_subject1.npz")


def load_checkpoints(paths, device, study):
  sensing = study_noise(study)
  saved, fingerprints = {}, {}
  shared = None
  core_budget = None
  for key, path in paths.items():
    state, sha = load_hashed_checkpoint(path, device)
    cfg = evaluation_config(state)
    inp = cfg.estimator_inputs
    if not (
      inp
      and inp.residual_actor
      and inp.group == ("belief" if key == "belief_nll1" else key)
    ):
      raise ValueError(f"{path}: expected tracking {key} residual checkpoint")
    if key != "belief_nll1":
      if core_budget is not None and state["collected_steps"] != core_budget:
        raise ValueError("GT, Mean and Belief must use matched training budgets")
      core_budget = state["collected_steps"]
    identity = (
      state["training_seed"],
      state["collected_steps"],
      cfg.initial_prior,
      inp.measurement_noise,
      cfg.history_length,
      inp.policy_version,
    )
    if shared is not None and (identity[:1] + identity[2:] != shared[:1] + shared[2:]):
      raise ValueError("Checkpoints differ in training seed, budget, prior or sensing")
    shared = identity
    saved[key] = state
    fingerprints[key] = dict(
      sha256=sha,
      training_seed=identity[0],
      collected_steps=identity[1],
      train_reward=asdict(cfg.reward),
    )
  if shared is None:
    raise ValueError("Expected GT, Mean and Belief checkpoints")
  _, _, prior, measurement, _, version = shared
  gt = saved["gt"]["runner_config"]["estimator_inputs"]
  noise = dict(
    initial_prior=asdict(prior),
    measurement_noise=asdict(measurement),
    heading_std=sensing["heading_std"],
    gt_pose_std=gt["gt_pose_std"],
    gt_velocity_std=gt["gt_velocity_std"],
  )
  if version == "v9":
    noise["xy_std"] = sensing["xy_std"]
  return saved, fingerprints, noise


def frequency_manifest(base, hz):
  manifest: dict = dict(
    base,
    heading_hz=hz,
    routes={
      mode: route
      for mode, route in base.get("routes", ROUTES).items()
      if hz == base["frequencies"][0] or mode != "GT"
    },
    study_identity=base["identity"],
  )
  manifest.pop("identity")
  manifest["identity"] = digest(manifest)
  return manifest


def freeze(folder, manifest):
  folder.mkdir(parents=True, exist_ok=True)
  path = folder / "manifest.json"
  if (
    path.exists()
    and load_manifest(folder, allow_pending=True)["identity"] != manifest["identity"]
  ):
    raise ValueError(f"Different tracking study already exists in {folder}")
  atomic_json(path, manifest)


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument(
    "command",
    choices=("run", "report", "posterior", "posterior-report"),
    nargs="?",
    default="run",
  )
  parser.add_argument("--config", type=Path)
  parser.add_argument("--output", type=Path)
  parser.add_argument(
    "--condition", choices=("nominal", *CONDITIONS), default="nominal"
  )
  parser.add_argument(
    "--heading-hz",
    type=float,
    help="Run one frequency from the configured study.",
  )
  parser.add_argument("--pilot", action="store_true")
  parser.add_argument("--dry-run", action="store_true")
  parser.add_argument("--device")
  parser.add_argument("--num-envs", type=int)
  parser.add_argument("--no-compile", action="store_true")
  args = parser.parse_args()
  if args.config is None:
    args.config = Path(
      "eval_eit_posterior_v8.toml"
      if args.command.startswith("posterior")
      else "eval_eit_tracking_v8.toml"
    )
  with args.config.open("rb") as stream:
    settings = tomllib.load(stream)
  rates = study_frequencies(
    settings["study"].get("external_measurement_hz", list(FREQUENCIES))
  )
  routes = dict(ROUTES)
  if "belief_nll1" in settings["checkpoints"]:
    routes["Belief-NLL1-in-Loop"] = ("belief_nll1", "belief_nll1")
  paths, clips, seeds, output, execution = read_settings(
    args.config, routes=routes, cfg=settings
  )
  diagnose = args.command.startswith("posterior")
  if diagnose:
    output = output / "posterior-odometry"
  folder = (
    (args.output or output) / ("pilot" if args.pilot else "full") / args.condition
  )
  if args.command == "posterior-report":
    from supermimic.validation.posterior_v8_report import build_report

    build_report(folder)
    return
  if args.command == "report":
    frequency_report(folder)
    return
  if args.heading_hz is not None and args.heading_hz not in rates:
    parser.error(f"--heading-hz must be one of the configured rates {rates}")
  saved, checkpoints, noise = load_checkpoints(
    paths,
    "cpu" if args.dry_run else args.device or execution["device"],
    settings["study"],
  )
  if args.pilot:
    clips = [p for p in clips if p.name in PILOT]
    if len(clips) != len(PILOT):
      raise ValueError("Pilot requires both reference clips")
    seeds = seeds[:1]
  base = manifest_for(clips, seeds, checkpoints, routes)
  kb, ko = CONDITIONS.get(args.condition, (1, 1))
  base.update(
    protocol="eit_v9_planar_tracking_v1"
    if "xy_std" in noise
    else "eit_v8_heading_tracking_v1",
    packet_std_fields=[name for name in ("heading_std", "xy_std") if name in noise],
    frequencies=rates,
    pilot=args.pilot,
    kappa_b=kb,
    kappa_o=ko,
    **noise,
  )
  if diagnose:
    base["root_posterior"] = (
      "rpv9-planar-v2" if "xy_std" in noise else "rpv9-heading-v2"
    )
  if args.pilot:
    for motion in base["motions"]:
      motion["steps"] = min(32, motion["steps"])
  del base["identity"]
  base["identity"] = digest(base)
  frequencies = [hz for hz in rates if args.heading_hz is None or hz == args.heading_hz]
  args.layout, args.record_belief_posterior, args.audit_controls = (
    "mixed",
    False,
    args.pilot,
  )
  capacity = execution["num_envs"] if args.num_envs is None else args.num_envs
  if capacity < 1:
    parser.error("--num-envs must be positive")
  if not args.dry_run:
    folder.mkdir(parents=True, exist_ok=True)
    with FileLock(str(folder / ".manifest.lock")):
      freeze(folder, base)
  for hz in frequencies:
    manifest = frequency_manifest(base, hz)
    dest = folder / f"{hz}Hz"
    print(
      f"{hz:g} Hz: {len(clips)} clips × {len(seeds)} seeds × {len(manifest['routes'])} methods",
      flush=True,
    )
    if args.dry_run:
      continue
    dest.mkdir(parents=True, exist_ok=True)
    with FileLock(str(dest / ".study.lock"), timeout=0):
      freeze(dest, manifest)
      run(
        args, clips, manifest, saved, args.device or execution["device"], capacity, dest
      )
  if not args.dry_run and args.heading_hz is None:
    frequency_report(folder)
    if diagnose:
      from supermimic.validation.posterior_v8_report import build_report

      build_report(folder)


if __name__ == "__main__":
  main()
