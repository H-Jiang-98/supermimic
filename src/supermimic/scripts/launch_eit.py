"""Launch the configured EIT methods, action modes and seeds."""

from __future__ import annotations

import argparse
import asyncio
import glob
import math
import os
import shlex
import tomllib
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

from supermimic.eit_methods import METHODS, POLICY_VERSIONS
from supermimic.initial_prior import InitialPriorConfig
from supermimic.measurement_frequency import noise_range, training_frequency_range
from supermimic.reward_config import REWARD_WEIGHTS, TrackingRewardCfg

JACOBIAN_GRAD_OPTIONS = (
  "cov_fit_transition_jacobian_grad",
  "policy_transition_jacobian_grad",
)


@dataclass(frozen=True)
class Paths:
  environment_root: str
  checkpoint_root: str
  dataset_root: str
  experiment: str
  motion_file: str
  initialization_file: str = ""


def _child(root: Path, relative: str) -> Path:
  path = Path(relative)
  if path == Path(".") or path.is_absolute() or ".." in path.parts:
    raise ValueError(f"Expected a path relative to {root}, got {relative!r}")
  return root / path


def _training_args(settings: dict) -> list[str]:
  # Scheduling and output identity belong to the launcher. The worker's
  # argparse parser validates the training options, including network widths.
  reserved = {
    "lambda_NLL",
    "lambda_nll",
    "group",
    "residual_actor",
    "seed",
    "device",
    "motion_file",
    "output",
    "run_name",
    "resume",
    "resume_reference",
    "prepare_initialization",
    "initialization",
    "help",
  }
  args = []
  for name, value in settings.items():
    if not name.isidentifier() or name in reserved:
      raise ValueError(f"Invalid [training] option: {name}")
    if name == "max_episode_steps" and (type(value) is not int or value < 1):
      raise ValueError("training.max_episode_steps must be a positive integer")
    if name == "external_measurement_hz":
      if "heading_min_hz" in settings or "heading_max_hz" in settings:
        raise ValueError("Use external_measurement_hz or heading_min_hz/heading_max_hz")
      lo, hi = training_frequency_range(value)
      args.extend([f"--heading-min-hz={lo}", f"--heading-max-hz={hi}"])
      continue
    flag = "--" + name.replace("_", "-")
    if name in ("xy_std", "heading_std"):
      args.extend([flag, *map(str, noise_range(value, name))])
    elif (
      name in ("store_compact_cov", "use_prio_history_for_cov")
      or name in JACOBIAN_GRAD_OPTIONS
    ):
      if type(value) is not bool:
        raise ValueError(f"{name} must be a boolean")
      args.append(flag if value else "--no-" + name.replace("_", "-"))
    elif name in ("eager", "policy_cuda_graphs", "stepwise_motion_encoder"):
      if type(value) is not bool:
        raise ValueError(f"training.{name} must be a boolean")
      if value:
        args.append(flag)
    elif isinstance(value, list) and value and all(type(v) is int for v in value):
      args.extend([flag, *map(str, value)])
    elif type(value) in (int, float, str):
      args.append(f"{flag}={value}")
    else:
      raise ValueError(f"Invalid value for training.{name}: {value!r}")
  return args


def _indices(values: list[int], label: str) -> list[int]:
  if (
    not isinstance(values, list)
    or not values
    or any(type(v) is not int or v < 0 for v in values)
    or len(set(values)) != len(values)
  ):
    raise ValueError(
      f"{label} requires a nonempty list of distinct nonnegative integers"
    )
  return values


def _mujoco_args(env: dict) -> list[str]:
  table = env
  for key in ("sim", "mujoco"):
    if not isinstance(table, dict) or set(table) != {key}:
      raise ValueError("Expected [env.sim.mujoco]")
    table = table[key]
  if not isinstance(table, dict) or table.keys() - {"iterations", "ls_iterations"}:
    raise ValueError("[env.sim.mujoco] accepts iterations and ls_iterations")
  args = []
  for name, value in table.items():
    if type(value) is not int or value < 0:
      raise ValueError(f"env.sim.mujoco.{name} must be a nonnegative integer")
    args.append(f"--env.sim.mujoco.{name.replace('_', '-')}={value}")
  return args


def resolve_paths(settings: dict, base: Path):
  paths = Paths(**settings)
  if not isinstance(paths.initialization_file, str):
    raise ValueError("paths.initialization_file must be a string")
  if not all(
    isinstance(v, str) and v.strip()
    for k, v in settings.items()
    if k != "initialization_file"
  ):
    raise ValueError("[paths] values must be nonempty strings")
  environment = base / Path(paths.environment_root).expanduser()
  output = _child(base / Path(paths.checkpoint_root).expanduser(), paths.experiment)
  motion = _child(base / Path(paths.dataset_root).expanduser(), paths.motion_file)
  return environment, motion, output


def worker_command(config: dict, environment: Path, motion: Path) -> list[str]:
  validation = config.get("wm validation", {})
  limits = {
    "validation_stride": 2,
    "validation_batch_size": 1,
    "cov_validation_pairs": 1,
    "cov_validation_windows": 1,
    "cov_validation_horizon": 1,
  }
  if validation.keys() - limits.keys():
    raise ValueError(
      f"Unknown [wm validation] options: {validation.keys() - limits.keys()}"
    )
  for name, value in validation.items():
    if type(value) is not int or value < limits[name]:
      raise ValueError(f"wm validation.{name} must be an integer >= {limits[name]}")
    if name in config["training"]:
      raise ValueError(f"Duplicate {name} in [training] and [wm validation]")
  common = [
    str(environment / ".venv/bin/python"),
    "-m",
    "supermimic.scripts.train_eit",
    "--motion-file",
    str(motion),
    "--device",
    "cuda:0",
    *_training_args(config["training"]),
    *_training_args(validation),
  ]
  for name, value in config.get("initial_belief", {}).items():
    flag = "--prior-" + name.replace("_", "-")
    if isinstance(value, list):
      common.extend([flag, *map(str, value)])
    else:
      common.append(f"{flag}={value}")
  reward = config.get("reward", {})
  if not isinstance(reward, dict) or reward.keys() - {
    "reward_version",
    *REWARD_WEIGHTS,
  }:
    raise ValueError("Unknown [reward] settings")
  TrackingRewardCfg(**reward)
  for name, value in reward.items():
    flag = (
      "reward-version"
      if name == "reward_version"
      else "reward-" + name.replace("_", "-")
    )
    common.append(f"--{flag}={value}")
  if "env" in config:
    common.extend(_mujoco_args(config["env"]))
  return common


def plan(config: dict, base: Path):
  if set(config) - {"env", "wm validation", "initial_belief", "reward"} != {
    "paths",
    "training",
    "methods",
  } or not all(isinstance(table, dict) for table in config.values()):
    raise ValueError("Expected [paths], [training] and [methods] tables")
  environment, motion, output = resolve_paths(config["paths"], base)
  # Older configs may forward scalar --prior-* options through [training].
  training = dict(config["training"])
  samples = training.pop("samples", 1)
  if type(samples) is not int or samples != 1:
    raise ValueError("Expected training.samples=1 (one rollout per start)")
  prior_settings = {
    name: training.pop("prior_" + name)
    for name in InitialPriorConfig.names
    if "prior_" + name in training
  }
  prior_settings.update(config.get("initial_belief", {}))
  prior = InitialPriorConfig.from_settings(prior_settings)
  config = {**config, "training": training, "initial_belief": prior_settings}
  init_template = config["paths"].get("initialization_file", "")
  checkpoint_root = base / Path(config["paths"]["checkpoint_root"]).expanduser()
  methods = config["methods"]
  if not methods or set(methods) - set(METHODS):
    raise ValueError("Unknown or empty EIT method selection")
  prepare = defaultdict(list)
  train = defaultdict(list)
  seed_jobs = {}
  if config["training"].get("policy_version") not in POLICY_VERSIONS:
    raise ValueError("Expected training.policy_version v8 or v9")
  jobs = [
    (group, method)
    for group, entries in methods.items()
    for method in (entries if isinstance(entries, list) else [entries])
  ]
  if any(isinstance(entries, list) and not entries for entries in methods.values()):
    raise ValueError("Empty method variant list")
  runs = set()
  for group, method in jobs:
    if not isinstance(method, dict):
      raise ValueError(f"Expected table for methods.{group}")
    residuals = method.get("residual_actor", True)
    if type(residuals) is bool:
      residuals = [residuals]
    if (
      not isinstance(residuals, list)
      or not residuals
      or any(type(r) is not bool for r in residuals)
      or len(set(residuals)) != len(residuals)
    ):
      raise ValueError(
        "residual_actor must be a boolean or a list of distinct booleans"
      )
    weight = method.get("lambda_NLL")
    suffix = ""
    if weight is not None:
      if group not in ("mean", "belief"):
        raise ValueError("lambda_NLL variants require a mean or belief policy")
      if type(weight) not in (int, float) or not math.isfinite(weight) or weight < 0:
        raise ValueError("lambda_NLL must be finite and nonnegative")
      weight = float(weight) or 0.0
      suffix = "-lambda-" + str(weight).removesuffix(".0")
    if set(method) - {"residual_actor", "lambda_NLL", *JACOBIAN_GRAD_OPTIONS} != {
      "gpus",
      "seeds",
    }:
      raise ValueError(f"[methods.{group}] requires gpus and seeds")
    training = config["training"] | {
      k: method[k] for k in JACOBIAN_GRAD_OPTIONS if k in method
    }
    common = worker_command(config | {"training": training}, environment, motion)
    cov_grad, policy_grad = (training.get(k, True) for k in JACOBIAN_GRAD_OPTIONS)
    if any(k in training for k in JACOBIAN_GRAD_OPTIONS):
      suffix += f"-covjac-{'on' if cov_grad else 'off'}-policyjac-{'on' if policy_grad else 'off'}"
    if training.get("use_prio_history_for_cov"):
      suffix += "-prio-history"
    gpus = _indices(method["gpus"], f"methods.{group}.gpus")
    seeds = _indices(method["seeds"], f"methods.{group}.seeds")
    for i, seed in enumerate(seeds):
      gpu = gpus[i % len(gpus)]
      if init_template:
        init = (
          checkpoint_root
          / Path(init_template.replace("{seed}", str(seed))).expanduser()
        )
        if not init.is_file():
          raise ValueError(f"Missing paths.initialization_file for seed {seed}: {init}")
      else:
        history_suffix = (
          "_prio_history" if training.get("use_prio_history_for_cov") else ""
        )
        init = (
          output
          / "init"
          / f"seed{seed}{prior.initialization_suffix}{history_suffix}.pt"
        )
      args = [*common, "--seed", str(seed), "--initialization", str(init)]
      if not init_template:
        seed_jobs.setdefault(seed, (gpu, args))
      for residual in residuals:
        variant = f"{group}-{'residual' if residual else 'direct'}"
        variant += suffix
        destination = output / f"seed{seed}" / variant
        run_key = (group, seed, residual, weight, cov_grad, policy_grad)
        if run_key in runs:
          raise ValueError(f"Duplicate EIT run: {destination}")
        runs.add(run_key)
        train[gpu].append(
          [
            *args,
            *([] if weight is None else [f"--lambda-nll={weight}"]),
            "--group",
            group,
            *(["--residual-actor"] if residual else []),
            "--run-name",
            f"eit-{variant}-seed{seed}",
            "--output",
            str(destination),
          ]
        )
  for gpu, args in seed_jobs.values():
    prepare[gpu].append([*args, "--group", "mean", "--prepare-initialization"])
  return environment, motion, (prepare, train)


async def run_queue(gpu: int, commands: list[list[str]], environment: Path):
  env = dict(os.environ, CUDA_DEVICE_ORDER="PCI_BUS_ID", CUDA_VISIBLE_DEVICES=str(gpu))
  for key, value in (
    ("WANDB_MODE", "offline"),
    ("OMP_NUM_THREADS", "1"),
    ("PYTORCH_JIT", "0"),
    ("CUBLAS_WORKSPACE_CONFIG", ":4096:8"),
  ):
    env.setdefault(key, value)
  # Replay validation/indexing grows until the ring fills. Expandable segments
  # reuse memory for changing sizes while the policy graph retains its private pool.
  # Honor either spelling of an explicitly configured PyTorch allocator.
  setup = environment / "env.sh"
  if not setup.is_file() and not any(
    key in env for key in ("PYTORCH_ALLOC_CONF", "PYTORCH_CUDA_ALLOC_CONF")
  ):
    env["PYTORCH_ALLOC_CONF"] = "expandable_segments:True"
  for command in commands:
    print(f"GPU {gpu}  {shlex.join(command)}", flush=True)
    if setup.is_file():
      command = [
        "bash",
        "-c",
        # A sourced env.sh can replace the shell's positional arguments with set --.
        'readonly eit_launch_gpu="$2" && readonly -a eit_launch_command=("${@:3}") && '
        'source "$1" && export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES="$eit_launch_gpu" && '
        "if [[ ! -v PYTORCH_ALLOC_CONF && ! -v PYTORCH_CUDA_ALLOC_CONF ]]; then "
        'export PYTORCH_ALLOC_CONF=expandable_segments:True; fi && exec "${eit_launch_command[@]}"',
        "eit",
        str(setup),
        str(gpu),
        *command,
      ]
    try:
      process = await asyncio.create_subprocess_exec(*command, env=env)
    except OSError as error:
      raise RuntimeError(f"Cannot start EIT process on GPU {gpu}: {error}") from error
    try:
      status = await process.wait()
    except asyncio.CancelledError:
      if process.returncode is None:
        process.terminate()
      await process.wait()
      raise
    if status:
      raise RuntimeError(f"EIT process on GPU {gpu} exited with status {status}")


async def launch(phases, environment):
  for queues in phases:
    await asyncio.gather(
      *(run_queue(gpu, jobs, environment) for gpu, jobs in queues.items())
    )


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--config", type=Path, default=Path("train_eit_v9.toml"))
  parser.add_argument(
    "--dry-run", action="store_true", help="Print GPU queues without starting workers"
  )
  args = parser.parse_args()
  try:
    with args.config.open("rb") as stream:
      environment, motion, phases = plan(
        tomllib.load(stream), args.config.resolve().parent
      )
    if args.dry_run:
      for queues in phases:
        for gpu, jobs in queues.items():
          for cmd in jobs:
            print(f"GPU {gpu}  {shlex.join(cmd)}")
      return
    if not os.access(environment / ".venv/bin/python", os.X_OK):
      raise ValueError(f"Missing executable: {environment}/.venv/bin/python")
    if not any(Path(match).is_file() for match in glob.iglob(str(motion))):
      raise ValueError(f"No motion files matched {motion}")
    asyncio.run(launch(phases, environment))
  except (KeyError, TypeError, ValueError, OSError, RuntimeError) as error:
    parser.exit(1, f"EIT launch failed: {error}\n")


if __name__ == "__main__":
  main()
