"""Runner configuration resolution from training flags and saved runs."""

from __future__ import annotations

import json
from dataclasses import asdict

import pytest

from supermimic.learners.policy_learner import (
  ActorCriticPolicyLearnerCfg,
  BpttPolicyLearnerCfg,
)
from supermimic.runners.run_config import check_representation_matches, load_runner_cfg
from supermimic.runners.supermimic_runner import SuperMimicRunnerCfg


def _serialized(cfg: SuperMimicRunnerCfg) -> dict:
  """What wandb hands back: the cfg after a JSON round-trip."""
  return json.loads(json.dumps(asdict(cfg)))


@pytest.mark.parametrize(
  "policy_cls", [ActorCriticPolicyLearnerCfg, BpttPolicyLearnerCfg]
)
def test_roundtrip_identity(policy_cls):
  # Non-default sizes: a rebuild that ignored the config would still match on
  # defaults; the tuple field doubles as the list-vs-tuple coercion check.
  cfg = SuperMimicRunnerCfg(
    dynamics_hidden_dims=(128, 128),
    latent_dim=64,
    policy=policy_cls(),
    log_root="custom_logs",
  )
  rebuilt = load_runner_cfg({"runner_cfg": _serialized(cfg)})
  assert type(rebuilt.policy) is policy_cls
  assert rebuilt == cfg


def test_unknown_keys_ignored():
  raw = _serialized(SuperMimicRunnerCfg())
  raw["removed_field"] = 3
  raw["tasks"]["velocity"]["also_removed"] = 1
  assert load_runner_cfg({"runner_cfg": raw}) == SuperMimicRunnerCfg()


def test_missing_fields_warn_with_dotted_paths(capsys):
  raw = _serialized(SuperMimicRunnerCfg())
  del raw["dynamics_hidden_dims"]
  del raw["log_root"]
  del raw["tasks"]["velocity"]["window_frames"]
  rebuilt = load_runner_cfg({"runner_cfg": raw})
  assert rebuilt.log_root == "logs"
  out = capsys.readouterr().out
  assert "dynamics_hidden_dims" in out
  assert "log_root" in out
  assert "tasks.velocity.window_frames" in out


def test_legacy_wandb_preserves_logged_reward_weights_and_stds():
  runner = _serialized(SuperMimicRunnerCfg())
  del runner["reward"]
  env = {
    "rewards": {
      "motion_body_lin_vel": {"weight": 2.5, "params": {"std": 0.4}},
      "joint_limit": {"weight": -0.75},
      "action_rate_l2": None,
    }
  }
  restored = load_runner_cfg({"runner_cfg": runner, "env_cfg": env}).reward
  assert restored.reward_version == "v1" and restored.motion_body_lin_vel == 2.5
  assert restored.std.motion_body_lin_vel == 0.4 and restored.joint_limit == -0.75
  assert restored.action_rate_l2 == 0 and restored.motion_body_pos == 1


def test_missing_runner_cfg_raises():
  with pytest.raises(ValueError, match="runner_cfg"):
    load_runner_cfg({})
  with pytest.raises(ValueError, match="runner_cfg"):
    load_runner_cfg({"runner_cfg": {}})


def test_representation_must_match_task_id():
  check_representation_matches("SuperMimic-GenCoord-G1", "gencoord")
  check_representation_matches("SuperMimic-MaxCoord-G1", "maxcoord")
  with pytest.raises(ValueError, match="maxcoord"):
    check_representation_matches("SuperMimic-MaxCoord-G1", "gencoord")
  with pytest.raises(ValueError, match="gencoord"):
    check_representation_matches("SuperMimic-GenCoord-G1", "maxcoord")


@pytest.mark.parametrize(
  "table, key, flag, field, override",
  [
    (
      "env.rewards.motion_body_lin_vel",
      "weight",
      "--runner.reward.motion-body-lin-vel",
      "weight",
      1.0,
    ),
    (
      "runner.reward",
      "motion_body_lin_vel",
      "--env.rewards.motion_body_lin_vel.weight",
      "weight",
      1.0,
    ),
    (
      "env.rewards.motion_body_lin_vel.params",
      "std",
      "--runner.reward.std.motion-body-lin-vel",
      "std",
      1.0,
    ),
    (
      "runner.reward.std",
      "motion_body_lin_vel",
      "--env.rewards.motion_body_lin_vel.params.std",
      "std",
      1.0,
    ),
  ],
)
def test_reward_cli_default_overrides_toml(tmp_path, table, key, flag, field, override):
  from supermimic.scripts.train import parse_train_args

  path = tmp_path / "config.toml"
  path.write_text(f"[{table}]\n{key} = 2.5\n")
  argv = ["SuperMimic-GenCoord-G1", "--config", str(path)]
  for flags, expected in (([], 2.5), ([f"{flag}={override}"], override)):
    _, cfg = parse_train_args([*argv, *flags])
    physical = cfg.env.rewards["motion_body_lin_vel"]
    if field == "weight":
      assert physical.weight == cfg.runner.reward.motion_body_lin_vel == expected
    else:
      assert (
        physical.params["std"] == cfg.runner.reward.std.motion_body_lin_vel == expected
      )
