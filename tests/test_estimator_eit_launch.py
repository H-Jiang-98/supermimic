import asyncio
import json
import sys
import tomllib
from pathlib import Path

import pytest

from supermimic.scripts.launch_eit import launch, plan, run_queue


@pytest.fixture
def config():
  return {
    "paths": {
      "environment_root": "env",
      "dataset_root": "data",
      "checkpoint_root": "ckpt",
      "motion_file": "motions/*.npz",
      "experiment": "walk",
    },
    "training": {"policy_version": "v9", "mean_lr": 0.003, "hidden_dims": [32, 16]},
    "methods": {
      "mean": {"gpus": [3, 1], "seeds": [9, 2, 4]},
      "belief": {"gpus": [1], "seeds": [2, 5]},
    },
  }


def test_legacy_samples_option(config, tmp_path):
  default = plan(config, tmp_path)
  config["training"]["samples"] = 1
  assert plan(config, tmp_path) == default
  config["training"]["samples"] = 2
  with pytest.raises(ValueError, match="training.samples=1"):
    plan(config, tmp_path)


@pytest.mark.parametrize("absolute", [False, True])
def test_reuse_initialization(config, tmp_path, absolute):
  root = tmp_path / "ckpt"
  source = root / "previous" / "init"
  source.mkdir(parents=True)
  seeds = [9, 2] if not absolute else [9]
  for seed in seeds:
    (source / f"seed{seed}.pt").touch()
  config["paths"]["initialization_file"] = (
    str(source / "seed9.pt") if absolute else "previous/init/seed{seed}.pt"
  )
  for method in config["methods"].values():
    method["seeds"] = seeds
  _, _, (prepare, train) = plan(config, tmp_path)
  assert not prepare
  for cmds in train.values():
    for cmd in cmds:
      seed = cmd[cmd.index("--seed") + 1]
      assert Path(cmd[cmd.index("--initialization") + 1]) == source / f"seed{seed}.pt"
      assert (
        Path(cmd[cmd.index("--output") + 1]).parent == root / "walk" / f"seed{seed}"
      )
  (source / "seed9.pt").unlink()
  with pytest.raises(ValueError, match="Missing paths.initialization_file for seed 9"):
    plan(config, tmp_path)


def test_axis_prior_reaches_worker_and_initialization_identity(
  config, tmp_path, monkeypatch
):
  from unittest.mock import Mock

  from supermimic.scripts import train_eit

  config["training"] = {"policy_version": "v9"}

  def prepare():
    _, _, (jobs, _) = plan(config, tmp_path)
    return next(iter(jobs.values()))[0]

  def path(command):
    return command[command.index("--initialization") + 1]

  default = path(prepare())
  config["initial_belief"] = {"attitude": [0.03] * 3, "position": 0.03}
  assert path(prepare()) == default
  config["initial_belief"] = {
    "attitude": [0.01, 0.02, 0.03],
    "position": [0.04, 0.05, 0.06],
  }
  cmd = prepare()
  assert path(cmd) != default

  class Checked(Exception):
    pass

  def inspect(env, cfg, *args, **kwargs):
    assert cfg.initial_prior.std == (
      0.01,
      0.02,
      0.03,
      0.04,
      0.05,
      0.06,
      0.20,
      0.12,
      0.006,
      0.30,
    )
    raise Checked

  monkeypatch.setattr(sys, "argv", cmd[2:])
  monkeypatch.setattr(train_eit, "create_env", Mock())
  monkeypatch.setattr(train_eit, "SuperMimicRunner", inspect)
  monkeypatch.setenv("WANDB_MODE", "disabled")
  with pytest.raises(Checked):
    train_eit.main()


@pytest.mark.parametrize(
  "invalid",
  [[0.1], [0.1, 0.2], [1, 2, 3, 4], 0, -1, [1, True, 2], float("inf"), float("nan")],
)
def test_invalid_pose_prior_is_rejected_by_launcher(config, tmp_path, invalid):
  config["initial_belief"] = {"position": invalid}
  with pytest.raises(ValueError, match="position"):
    plan(config, tmp_path)


def test_reward_table_reaches_worker_and_validates_weights(config, tmp_path):
  config["reward"] = dict(
    reward_version="v1", action_rate_l2=0, motion_body_lin_vel=2.5
  )
  _, _, (_, train) = plan(config, tmp_path)
  for commands in train.values():
    for cmd in commands:
      assert {
        "--reward-version=v1",
        "--reward-action-rate-l2=0",
        "--reward-motion-body-lin-vel=2.5",
      } <= set(cmd)
  config["reward"]["action_rate_l2"] = True
  with pytest.raises(ValueError, match="finite numbers"):
    plan(config, tmp_path)


def test_env_setup_can_replace_positional_arguments(tmp_path):
  (tmp_path / "env.sh").write_text(
    "set -- major minor\n"
    'export EIT_TEST_VERSION="$1.$2" CUDA_VISIBLE_DEVICES=0 CUDA_DEVICE_ORDER=FASTEST_FIRST\n'
  )
  output = tmp_path / "worker result.json"
  arguments = ["--motion-file", "motion clips/*.npz", "", "value with spaces"]
  worker = (
    "import json, os, sys\n"
    "from pathlib import Path\n"
    "keys = ('EIT_TEST_VERSION', 'CUDA_VISIBLE_DEVICES', 'CUDA_DEVICE_ORDER')\n"
    "Path(sys.argv[1]).write_text(json.dumps([[os.environ[k] for k in keys], sys.argv[2:]]))"
  )
  command = [sys.executable, "-c", worker, str(output), *arguments]
  asyncio.run(run_queue(3, [command], tmp_path))
  assert json.loads(output.read_text()) == [
    ["major.minor", "3", "PCI_BUS_ID"],
    arguments,
  ]


@pytest.mark.parametrize("compact", [True, False])
def test_posterior_storage_flag_reaches_worker(config, tmp_path, compact):
  config["training"]["store_compact_cov"] = compact
  _, _, (_, training) = plan(config, tmp_path)
  flag = "--store-compact-cov" if compact else "--no-store-compact-cov"
  assert all(flag in cmd for jobs in training.values() for cmd in jobs)


def test_history_cov_separates_training_output_and_run_name(config, tmp_path):
  def identities():
    _, _, (_, training) = plan(config, tmp_path)
    return [
      (Path(cmd[cmd.index("--output") + 1]), cmd[cmd.index("--run-name") + 1])
      for jobs in training.values()
      for cmd in jobs
    ]

  baseline = identities()
  config["training"]["use_prio_history_for_cov"] = False
  assert identities() == baseline
  config["training"]["use_prio_history_for_cov"] = True
  for (path, name), (old_path, old_name) in zip(identities(), baseline, strict=True):
    assert path == old_path.with_name(old_path.name + "-prio-history")
    assert name == old_name.replace("-seed", "-prio-history-seed")


def test_duplicate_implicit_and_explicit_jacobian_defaults(config, tmp_path):
  config["training"]["policy_version"] = "v8"
  base = dict(config["methods"]["belief"], lambda_NLL=1)
  config["methods"] = {
    "belief": [base, dict(base, policy_transition_jacobian_grad=True)]
  }
  with pytest.raises(ValueError, match="Duplicate EIT run"):
    plan(config, tmp_path)


@pytest.mark.parametrize(
  "allocator_env,from_setup",
  [
    (None, False),
    ("PYTORCH_ALLOC_CONF", False),
    ("PYTORCH_CUDA_ALLOC_CONF", False),
    ("PYTORCH_ALLOC_CONF", True),
    ("PYTORCH_CUDA_ALLOC_CONF", True),
  ],
)
def test_launch_shared_seeds_and_gpu_queues(
  config, tmp_path, monkeypatch, allocator_env, from_setup
):
  for key in ("PYTORCH_ALLOC_CONF", "PYTORCH_CUDA_ALLOC_CONF"):
    monkeypatch.delenv(key, raising=False)
  if allocator_env is not None and not from_setup:
    monkeypatch.setenv(allocator_env, "expandable_segments:False")
  expected_allocator = {
    allocator_env or "PYTORCH_ALLOC_CONF": (
      "expandable_segments:False" if allocator_env else "expandable_segments:True"
    )
  }
  environment, motion, phases = plan(config, tmp_path)
  assert motion == tmp_path / "data/motions/*.npz"
  python = environment / ".venv/bin/python"
  python.parent.mkdir(parents=True)
  setup = f"export EIT_TEST_DIR={tmp_path}\n"
  if from_setup:
    setup += f"export {allocator_env}=expandable_segments:False\n"
  (environment / "env.sh").write_text(setup)
  # A tiny worker claims its physical card for the life of the process. A
  # second worker on the same card would fail the exclusive file creation.
  python.write_text(
    f"#!{sys.executable}\n"
    + "import os\nassert {k: os.environ[k] for k in "
    + f"('PYTORCH_ALLOC_CONF', 'PYTORCH_CUDA_ALLOC_CONF') if k in os.environ}} == {expected_allocator!r}\n"
    + """
import json, os, sys, time
from pathlib import Path
root = Path(os.environ["EIT_TEST_DIR"])
gpu = os.environ["CUDA_VISIBLE_DEVICES"]
busy = root / f"busy-{gpu}"
with busy.open("x"):
  args = sys.argv[1:]
  value = lambda flag: args[args.index(flag) + 1]
  assert value("--device") == "cuda:0"
  assert "--mean-lr=0.003" in args
  assert args[args.index("--hidden-dims")+1:args.index("--hidden-dims")+3] == ["32", "16"]
  init = Path(value("--initialization"))
  if "--prepare-initialization" in args:
    assert value("--group") == "mean"
    init.parent.mkdir(parents=True, exist_ok=True)
    init.touch(exist_ok=False)
  else:
    group, seed = value("--group"), value("--seed")
    assert init.is_file() and init.stem == f"seed{seed}"
    output = Path(value("--output"))
    assert output == root / "ckpt/walk" / f"seed{seed}" / f"{group}-residual"
    with (root / f"jobs-{gpu}").open("a") as log:
      print(json.dumps([group, int(seed)]), file=log)
  time.sleep(.02)
busy.unlink()
"""
  )
  python.chmod(0o755)
  asyncio.run(launch(phases, environment))
  jobs = {
    f.name: [json.loads(line) for line in f.read_text().splitlines()]
    for f in tmp_path.glob("jobs-*")
  }
  assert jobs == {
    "jobs-3": [["mean", 9], ["mean", 4]],
    "jobs-1": [["mean", 2], ["belief", 2], ["belief", 5]],
  }
  assert len(list((tmp_path / "ckpt/walk/init").glob("*.pt"))) == 4


@pytest.mark.parametrize(
  "key,value",
  [
    ("seeds", [2, 2]),
    ("seeds", [True]),
    ("gpus", []),
    ("gpus", [-1]),
  ],
)
def test_invalid_method(config, tmp_path, key, value):
  config["methods"]["mean"][key] = value
  with pytest.raises(ValueError, match=rf"methods\.mean\.{key}"):
    plan(config, tmp_path)


@pytest.mark.parametrize("group", ["A", "B", "C"])
def test_retired_groups_rejected_by_launcher_and_worker(
  config, tmp_path, monkeypatch, group
):
  from supermimic.scripts import train_eit

  config["methods"] = {group: {"gpus": [0], "seeds": [1]}}
  with pytest.raises(ValueError, match="EIT method"):
    plan(config, tmp_path)
  monkeypatch.setattr(
    sys, "argv", ["train_eit", "--group", group, "--motion-file", "unused.npz"]
  )
  with pytest.raises(SystemExit) as rejected:
    train_eit.main()
  assert rejected.value.code == 2


@pytest.mark.parametrize("version", ["v8", "v9"])
def test_checked_in_tracking_config_plans_matching_version(version):
  root = Path(__file__).resolve().parents[1]
  with (root / f"train_eit_{version}.toml").open("rb") as stream:
    config = tomllib.load(stream)
  _, _, (prepare, train) = plan(config, root)
  assert prepare and train
  for queues in (prepare, train):
    for commands in queues.values():
      for cmd in commands:
        assert f"--policy-version={version}" in cmd
        assert cmd[cmd.index("--group") + 1] in ("gt", "mean", "belief")


@pytest.mark.parametrize("version", [None, "v5", "v6", "v7"])
def test_launcher_rejects_retired_or_unversioned_config(config, tmp_path, version):
  if version is None:
    config["training"].pop("policy_version")
  else:
    config["training"]["policy_version"] = version
  with pytest.raises(ValueError, match="policy_version"):
    plan(config, tmp_path)


@pytest.mark.parametrize(
  "setting,expected",
  [(False, ["direct"]), (True, ["residual"]), ([False, True], ["direct", "residual"])],
)
def test_explicit_action_modes(config, tmp_path, setting, expected):
  config["methods"] = {"gt": {"gpus": [1], "seeds": [2027], "residual_actor": setting}}
  _, _, (_, train) = plan(config, tmp_path)
  assert [Path(cmd[-1]).name for cmd in train[1]] == [f"gt-{mode}" for mode in expected]


def test_output_cannot_be_overridden_by_training_options(config, tmp_path):
  config["training"]["output"] = "old-records"
  with pytest.raises(ValueError, match="output"):
    plan(config, tmp_path)


@pytest.mark.parametrize(
  "solver,expected",
  [
    (None, (10, 20)),
    ({"iterations": 20, "ls_iterations": 50}, (20, 50)),
    ({"ls_iterations": 35}, (10, 35)),
  ],
)
def test_mujoco_limits_reach_model(config, tmp_path, monkeypatch, solver, expected):
  import mujoco

  from supermimic.scripts import train_eit

  if solver is not None:
    config["env"] = {"sim": {"mujoco": solver}}
  _, _, phases = plan(config, tmp_path)
  flags = [
    f"--env.sim.mujoco.{key.replace('_', '-')}={value}"
    for key, value in (solver or {}).items()
  ]
  for phase in phases:
    for jobs in phase.values():
      for cmd in jobs:
        assert [arg for arg in cmd if arg.startswith("--env.sim.mujoco.")] == flags

  class ModelChecked(Exception):
    pass

  def inspect_model(cfg, num_envs, device):
    model = mujoco.MjModel.from_xml_string("<mujoco/>")
    cfg.sim.mujoco.apply(model)
    assert (model.opt.iterations, model.opt.ls_iterations) == expected
    raise ModelChecked

  command = next(iter(phases[0].values()))[0]
  monkeypatch.setattr(sys, "argv", command[2:])
  monkeypatch.setattr(train_eit, "create_env", inspect_model)
  monkeypatch.setenv("WANDB_MODE", "disabled")
  with pytest.raises(ModelChecked):
    train_eit.main()


@pytest.mark.parametrize("limit", [None, 1, 7, 1000])
def test_episode_timeout_at_requested_control_step(
  config, tmp_path, monkeypatch, limit
):
  import torch
  from mjlab.envs import ManagerBasedRlEnv

  from supermimic.scripts import train_eit

  if limit is not None:
    config["training"]["max_episode_steps"] = limit
  _, _, (prepare, _) = plan(config, tmp_path)

  class TimeoutChecked(Exception):
    pass

  def inspect_timeout(cfg, num_envs, device):
    raw = object.__new__(ManagerBasedRlEnv)
    raw.cfg = cfg
    expected = 500 if limit is None else limit
    assert raw.max_episode_length == expected
    raw.episode_length_buf = torch.tensor([expected - 1, expected])
    term = cfg.terminations["time_out"]
    assert term.time_out and term.func(raw).tolist() == [False, True]
    raise TimeoutChecked

  monkeypatch.setattr(sys, "argv", next(iter(prepare.values()))[0][2:])
  monkeypatch.setattr(train_eit, "create_env", inspect_timeout)
  monkeypatch.setenv("WANDB_MODE", "disabled")
  with pytest.raises(TimeoutChecked):
    train_eit.main()


@pytest.mark.parametrize("limit", [0, -1, True, 1.5])
def test_invalid_episode_limit(config, tmp_path, limit):
  config["training"]["max_episode_steps"] = limit
  with pytest.raises(ValueError, match="max_episode_steps"):
    plan(config, tmp_path)


@pytest.mark.parametrize("option", ["eager", "policy_cuda_graphs"])
@pytest.mark.parametrize("enabled", [False, True])
def test_execution_flag_is_forwarded_to_both_phases(config, tmp_path, option, enabled):
  config["training"][option] = enabled
  _, _, phases = plan(config, tmp_path)
  for phase in phases:
    for jobs in phase.values():
      for command in jobs:
        assert ("--" + option.replace("_", "-") in command) == enabled


@pytest.mark.parametrize("option", ["eager", "policy_cuda_graphs"])
def test_execution_flag_requires_a_toml_boolean(config, tmp_path, option):
  config["training"][option] = "false"
  with pytest.raises(ValueError, match="boolean"):
    plan(config, tmp_path)


@pytest.mark.parametrize(
  "requested,eager,expected",
  [(False, False, False), (True, False, True), (True, True, False)],
)
def test_worker_graph_flag_and_eager_override(
  tmp_path, monkeypatch, requested, eager, expected
):
  from types import SimpleNamespace

  from supermimic.scripts import train_eit

  class ConfigurationChecked(Exception):
    pass

  def inspect_training(*args, policy_cuda_graphs):
    assert policy_cuda_graphs is expected
    raise ConfigurationChecked

  flags = [
    "train_eit",
    "--motion-file=unused.npz",
    "--device=cpu",
    f"--output={tmp_path}",
  ]
  if requested:
    flags.append("--policy-cuda-graphs")
  if eager:
    flags.append("--eager")
  monkeypatch.setattr(sys, "argv", flags)
  monkeypatch.setenv("WANDB_MODE", "disabled")
  monkeypatch.setattr(
    train_eit, "create_env", lambda *a: SimpleNamespace(close=lambda: None)
  )
  monkeypatch.setattr(train_eit, "SuperMimicRunner", lambda *a, **kw: None)
  monkeypatch.setattr(train_eit, "EITTraining", inspect_training)
  with pytest.raises(ConfigurationChecked):
    train_eit.main()


@pytest.mark.parametrize(
  "validation",
  [
    None,
    {
      "validation_stride": 7,
      "validation_batch_size": 11,
      "cov_validation_pairs": 13,
    },
  ],
)
def test_validation_configuration_reaches_worker(
  config, tmp_path, monkeypatch, validation
):
  from types import SimpleNamespace

  from supermimic.scripts import train_eit

  if validation is not None:
    config["wm validation"] = validation
  expected = validation or dict(
    validation_stride=5, validation_batch_size=4, cov_validation_pairs=8192
  )
  _, _, phases = plan(config, tmp_path)
  for phase in phases:
    for jobs in phase.values():
      for command in jobs:
        for name, value in (validation or {}).items():
          assert f"--{name.replace('_', '-')}={value}" in command

  class ConfigurationChecked(Exception):
    pass

  def inspect_training(runner, loop_cfg, policy_cfg, **kwargs):
    assert loop_cfg.validation_stride == expected["validation_stride"]
    assert loop_cfg.validation_batch_size == expected["validation_batch_size"]
    assert runner.cfg.cov.validation_pairs == expected["cov_validation_pairs"]
    raise ConfigurationChecked

  command = next(iter(phases[0].values()))[0]
  monkeypatch.setattr(sys, "argv", command[2:])
  monkeypatch.setenv("WANDB_MODE", "disabled")
  monkeypatch.setattr(
    train_eit, "create_env", lambda *a: SimpleNamespace(close=lambda: None)
  )
  monkeypatch.setattr(
    train_eit, "SuperMimicRunner", lambda env, cfg, *a, **kw: SimpleNamespace(cfg=cfg)
  )
  monkeypatch.setattr(train_eit, "EITTraining", inspect_training)
  with pytest.raises(ConfigurationChecked):
    train_eit.main()


@pytest.mark.parametrize(
  "validation",
  [
    {"validation_stride": 1},
    {"validation_stride": True},
    {"validation_batch_size": 0},
    {"cov_validation_pairs": -1},
    {"cov_validation_pairs": 2.5},
    {"unknown": 3},
  ],
)
def test_invalid_model_validation_config(config, tmp_path, validation):
  config["wm validation"] = validation
  with pytest.raises(ValueError, match="wm validation"):
    plan(config, tmp_path)


def test_duplicate_validation_option_rejected(config, tmp_path):
  config["training"]["cov_validation_pairs"] = 8
  config["wm validation"] = {"cov_validation_pairs": 16}
  with pytest.raises(ValueError, match="Duplicate cov_validation_pairs"):
    plan(config, tmp_path)


@pytest.mark.parametrize(
  "value, rates", [(7.5, (7.5, 7.5)), ([1, 4.5], (1, 4.5)), (0, (0, 0))]
)
def test_external_measurement_launch_rates(config, tmp_path, value, rates):
  config["training"]["external_measurement_hz"] = value
  _, _, queues = plan(config, tmp_path)
  for queue in queues:
    for commands in queue.values():
      for cmd in commands:
        assert f"--heading-min-hz={rates[0]}" in cmd
        assert f"--heading-max-hz={rates[1]}" in cmd


@pytest.mark.parametrize("value", [True, -1, 51, [5, 1], [1], float("nan")])
def test_external_measurement_launch_rejects_invalid_rates(config, tmp_path, value):
  config["training"]["external_measurement_hz"] = value
  with pytest.raises(ValueError, match="external_measurement_hz"):
    plan(config, tmp_path)
