"""Independent soft-survival returns at the heads of recorded physical episodes."""

from __future__ import annotations

import math
from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path

import torch
from tensordict import TensorDict

from supermimic.belief import BeliefState
from supermimic.belief_provider import BeliefProvider
from supermimic.collection_observations import fuse_recorded_packet
from supermimic.critic_inputs import CriticInputConfig
from supermimic.envs.multi_task_world_model_env import MultiTaskWorldModelEnv
from supermimic.envs.world_model_env import BeliefRolloutStart
from supermimic.estimator import LieBeliefFilter
from supermimic.imagined_rollout import imagine_step, observe, prepare_rollout
from supermimic.motion_loader import motion_content_digest
from supermimic.replay_buffer import FieldSpec, ReplayBuffer
from supermimic.reward_config import TrackingRewardCfg
from supermimic.runners.eit_inference import load_evaluation_models
from supermimic.runners.eit_snapshots import file_sha256
from supermimic.scripts.eval_eit import evaluation_env_config
from supermimic.scripts.train_utils import create_env
from supermimic.tasks.env_cfgs import configure_tracking_reward
from supermimic.utils.lie_state import LieState


def _head(ep, env, estimator, motion_digest, external_std):
  device = env.device
  ids = torch.tensor([ep["env_id"]], device=device)
  sensor = ep["sensor"][:1].to(device)
  batch = TensorDict(
    {
      "state": ep["full_state"][:1],
      "sensor_window": sensor[:, None].repeat(1, 5, 1),
      "sim_ctx": ep["sim_ctx"][:1],
      "prev_action": sensor[:, 64:93],
      "alignment_rotation": ep["alignment_rotation"][None],
      "alignment_translation": ep["alignment_translation"][None],
      "motion_time": torch.tensor([ep["start_frame"]]),
      "time_index": ids * 0,
      "segment_time": ids * 0,
      "episode_id": ids,
    },
    batch_size=[1],
    device=device,
  )
  belief = None
  if not env.unfiltered_policy:
    prior = BeliefState(
      LieState.from_full(ep["prior_mean"][None].to(device)),
      ep["prior_covariance"][None].to(device),
    )
    belief = estimator.correct(prior, sensor[:, :64])
    belief = fuse_recorded_packet(estimator, belief, ep, slice(0, 1), external_std)
  return BeliefRolloutStart(
    batch,
    belief,
    env._policy_model_version(),
    env.replay_buffer,
    env.replay_buffer.insert_count,
    motion_digest,
  )


@torch.no_grad()
def _rollout(actor, env, start, horizon, gamma, generator):
  state = start.batch["state"]
  noise_args = dict(device=state.device, dtype=state.dtype, generator=generator)
  measurement = torch.randn(horizon, len(start), 64, **noise_args)
  gt = (
    torch.randn(horizon, len(start), 9, **noise_args) if env.unfiltered_policy else None
  )
  prepared = prepare_rollout(env, start, horizon, measurement, gt)
  returns, survival, live_tail, invalid = _return_prefix(
    actor, env, prepared, measurement, gamma
  )
  if invalid.any():
    raise FloatingPointError("Invalid imagined diagnostic rollout")
  last_frame = env.motion.last_frame(start.motion_times)
  return {
    "steps": horizon,
    "clip_horizon_reached": bool(
      (start.motion_times + horizon - 1 >= last_frame).item()
    ),
    "return_samples": returns.tolist(),
    "return_mean": float(returns.mean()),
    "samples_with_unscored_tail": int(live_tail.sum()),
    "discounted_tail_weight_mean": float(gamma**horizon * survival.mean()),
  }


def _return_prefix(actor, env, prepared, measurement, gamma):
  state = prepared.state
  obs, invalid = observe(env, prepared, state, 0)
  survival = torch.ones_like(invalid, dtype=torch.float64)
  live_tail = torch.full_like(invalid, gamma > 0)
  returns = torch.zeros_like(survival)
  for step, noise in enumerate(measurement.unbind()):
    state, reward, done, failed = imagine_step(
      env, prepared, state, actor(obs), noise, step
    )
    obs, bad_features = observe(env, prepared, state, step + 1)
    invalid = invalid | failed | bad_features
    returns += gamma**step * survival * reward
    continuation = 1 - done
    survival *= continuation
    # A product of positive continuations can underflow before a path ends.
    live_tail &= continuation > 0
  return returns, survival, live_tail, invalid


def _compare_returns(imagined, ep, physical, gamma, same_policy, same_reward=True):
  steps = imagined["steps"]
  estimate = imagined["return_mean"]
  complete = imagined["samples_with_unscored_tail"] == 0
  targets = physical["discounted_return"]
  full = targets[0] if targets is not None else None
  rewards = ep["reward"][:steps].double()
  prefix = None
  # Hard termination gives a known zero tail. A shorter censored trace does not.
  if len(rewards) == steps or full is not None:
    weights = torch.pow(
      gamma, torch.arange(len(rewards), device=rewards.device, dtype=rewards.dtype)
    )
    prefix = float(weights @ rewards)
  return {
    "env_id": ep["env_id"],
    "physical_reason": ep["reason"],
    "physical_return": full,
    "physical_prefix_return": prefix,
    "model_minus_physical_prefix": estimate - prefix
    if same_policy and prefix is not None
    else None,
    "model_minus_physical": estimate - full
    if complete and same_policy and full is not None
    else None,
    "critic_minus_model": physical["bootstrap_value"][0] - estimate
    if complete and same_reward
    else None,
  }


def _inference_device_view(saved, device):
  """Move device-sensitive calibration only; loaders copy the actual weights.

  Offline diagnostics load checkpoints on CPU, including large optimizer states.
  WorldModel's joint-calibration comparison requires a tensor on the inference
  device. A shallow view leaves the checkpoint and all optimizer tensors intact.
  """
  bundle = saved["world_model"]
  metadata = bundle["estimator"]
  return {
    **saved,
    "world_model": {
      **bundle,
      "estimator": {
        **metadata,
        "default_joint_pos": metadata["default_joint_pos"].to(device),
      },
    },
  }


@contextmanager
def _episode_head_environment(saved, cfg, record, device, motion_file):
  """A private frozen model and replay for independent episode-head diagnostics."""
  motion_file = Path(motion_file or record["motion_file"])
  if file_sha256(motion_file) != record["motion_sha256"]:
    raise ValueError("Recording's reference motion changed")
  env_cfg = evaluation_env_config(motion_file, record["seed"])
  configure_tracking_reward(env_cfg, cfg.reward)
  env = create_env(env_cfg, 1, device)
  try:
    wm, actor = load_evaluation_models(
      env, cfg, _inference_device_view(saved, device), device
    )
    estimator = LieBeliefFilter(
      wm.dynamics,
      cfg.estimator_inputs.measurement_noise,
      saved["world_model"]["estimator"]["default_joint_pos"].to(device),
      config=cfg.filter_config,
    )
    # The private replay identifies the starts reconstructed from this recording.
    replay = ReplayBuffer(
      {k: FieldSpec(dtype=torch.bool) for k in ("terminated", "truncated")},
      1,
      1,
      device,
    )
    imagined = MultiTaskWorldModelEnv(
      wm.dynamics,
      wm.representation,
      env,
      1,
      replay,
      actor.task_specs,
      cfg.history_length,
      cfg.termination_softness,
      device,
      replace(cfg.estimator_inputs, mode="train"),
      BeliefProvider(estimator, differentiable=True),
    )
    imagined.eit_critic = True
    imagined.critic_input_config = CriticInputConfig(
      **saved["critic"]["contract"]["config"]
    )
    digest = motion_content_digest(imagined.motion)
    if digest != record["motion_digest"]:
      raise ValueError("Loaded reference differs from recording")
    yield actor, imagined, estimator, digest
  finally:
    env.close()


@torch.no_grad()
def compare_episode_heads(
  saved, cfg, record, critic_scores, horizon, samples, seed, device, *, motion_file=None
):
  if samples != 1:
    raise ValueError("Imagined return diagnostics require samples=1")
  eval_cfg = replace(
    cfg, reward=TrackingRewardCfg.from_dict(critic_scores["record_reward"])
  )
  with _episode_head_environment(saved, eval_cfg, record, device, motion_file) as (
    actor,
    imagined,
    estimator,
    digest,
  ):
    generator = torch.Generator(device=device).manual_seed(seed)
    actor_source = "truth" if cfg.estimator_inputs.group == "gt" else "posterior"
    same_policy = actor_source == record["actor_state_source"]
    rows = []
    with imagined.readonly_policy_motion():
      for ep, physical in zip(
        record["episodes"], critic_scores["episodes"], strict=True
      ):
        start = _head(ep, imagined, estimator, digest, record.get("external_std"))
        values = _rollout(
          actor, imagined, start, horizon, critic_scores["gamma"], generator
        )
        values.update(
          _compare_returns(
            values,
            ep,
            physical,
            critic_scores["gamma"],
            same_policy,
            critic_scores["reward_matches_training"],
          )
        )
        rows.append(values)
    return {
      "horizon": horizon,
      "samples_per_episode": samples,
      "seed": seed,
      "return_scope": "soft_survival_discounted_prefix_without_bootstrap",
      "actor_state_source": actor_source,
      "behavior_policies_match": same_policy,
      "physical_actor_state_source": record["actor_state_source"],
      "episodes": rows,
    }


def episode_head_actor_gradients(
  saved, cfg, record, critic, seed, device, *, motion_file=None, max_episodes=4
):
  """Training-input actor gradients at independently recorded physical heads.

  Noise comes from a private seeded generator. The saved horizon and microbatch
  size apply to the available episode heads.
  """
  from supermimic.actor_gradient_diagnostics import actor_objective_gradients
  from supermimic.learners.belief_policy_learner import (
    BeliefActorCriticPolicyLearner,
    BeliefPolicyLearnerCfg,
  )

  if type(max_episodes) is not int or max_episodes < 1:
    raise ValueError("Gradient diagnostics need positive max_episodes")
  policy_cfg = BeliefPolicyLearnerCfg.from_checkpoint(saved["policy_config"])
  selected = record["episodes"][:max_episodes]
  device = torch.device(device)
  devices = (
    [device.index if device.index is not None else torch.cuda.current_device()]
    if device.type == "cuda"
    else []
  )
  with (
    torch.random.fork_rng(devices=devices),
    _episode_head_environment(saved, cfg, record, str(device), motion_file) as (
      actor,
      imagined,
      estimator,
      digest,
    ),
  ):
    learner = BeliefActorCriticPolicyLearner(actor, critic, imagined, policy_cfg)
    # The diagnostic must use the actual saved actor objective even if a later
    # environment version changes the nominal maximum reward.
    if policy_cfg.value_clipping:
      cap = saved["policy"].get("bootstrap_value_cap", learner._v_max)
      if not isinstance(cap, (int, float)) or not math.isfinite(cap) or cap <= 0:
        raise ValueError("Invalid saved bootstrap value cap")
      learner._v_max = float(cap)
    generator = torch.Generator(device=device).manual_seed(seed)
    with torch.no_grad(), imagined.readonly_policy_motion():
      starts = BeliefRolloutStart.cat(
        [
          _head(ep, imagined, estimator, digest, record.get("external_std"))
          for ep in selected
        ]
      )
      parameter = next(actor.parameters())
      measurement = torch.randn(
        policy_cfg.horizon,
        len(starts),
        64,
        dtype=parameter.dtype,
        device=device,
        generator=generator,
      )
      gt_noise = (
        torch.randn(
          policy_cfg.horizon,
          len(starts),
          9,
          dtype=parameter.dtype,
          device=device,
          generator=generator,
        )
        if cfg.estimator_inputs.group == "gt"
        else None
      )
    result = actor_objective_gradients(learner, starts, measurement, gt_noise)
  return {
    "seed": seed,
    "start_source": "independent_recorded_episode_heads",
    "episode_ids": [ep["env_id"] for ep in selected],
    "start_frames": [ep["start_frame"] for ep in selected],
    "actor_state_source": "truth"
    if cfg.estimator_inputs.group == "gt"
    else "posterior",
    **result,
  }
