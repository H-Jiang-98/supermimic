"""Two-stage world model fitting and stochastic value-gradient policy training.

Step checkpoints reuse common weight files and the model loop's atomic state
writer. Optimizer continuation is exact for fixed raw inputs/noises; simulator
and replay state are deliberately restarted after restoration.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
from collections.abc import Iterable
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import cast

import torch
import wandb
from filelock import FileLock
from tensordict import TensorDict

from supermimic.critic_inputs import (
  BeliefCritic,
  CriticInputConfig,
  critic_state_features,
)
from supermimic.eit_methods import BASELINES, LOCAL_METHODS
from supermimic.envs.world_model_env import BeliefRolloutStart
from supermimic.estimator_inputs import (
  EITInputConfig,
  EpisodeAlignment,
  build_actor_critic_goals_kernel,
)
from supermimic.learners.belief_policy_learner import (
  BeliefActorCriticPolicyLearner,
  BeliefPolicyLearnerCfg,
  policy_metrics_for_json,
)
from supermimic.local_control import privileged_goal
from supermimic.models import _CudaGraphNormalization
from supermimic.posterior_replay import (
  COMPACT_POSTERIOR_REPLAY_VERSION,
  POSTERIOR_REPLAY_VERSION,
)
from supermimic.representations import GenCoordRepresentation
from supermimic.runners.belief_training import (
  BeliefModelTraining,
  parameter_digest,
)
from supermimic.runners.eit_snapshots import file_sha256
from supermimic.runners.run_config import (
  EIT_INITIALIZATION_VERSION,
  EIT_POLICY_TRAINING_VERSION,
  EIT_V8_INITIALIZATION_VERSION,
  EIT_V8_POLICY_TRAINING_VERSION,
  LEGACY_INITIALIZATION_VERSION,
  validate_eit_checkpoint_contract,
)
from supermimic.runners.supermimic_runner import (
  Ratio,
  SuperMimicRunner,
  actor_checkpoint,
  build_actor,
  load_actor_checkpoint,
)
from supermimic.utils.lie_state import LieState
from supermimic.utils.profiling import PhaseTimer, StreamTimer, runtime_metadata
from supermimic.utils.validation import raise_if_invalid, rotation_valid
from supermimic.utils.wandb_artifacts import log_model_artifact

# The checkpoint rename commits a prepared set. A process interrupted during the
# remaining renames leaves the committed files here for the next locked recovery.
_PUBLICATION = ".eit-publication"
_INITIALIZING = ".eit-initializing"
_INTERVAL = ".eit-log-interval.json"
_WEIGHT_FILES = ("world_model.pt", "actor.pt", "critic.pt")


def _finish_publication(output: Path) -> None:
  staged = output / _PUBLICATION
  if staged.is_symlink():
    raise ValueError("Training publication directory must be local")
  if not staged.exists():
    return
  if any(staged.iterdir()) and not (staged / "staging").is_file():
    raise ValueError("Unrecognized training publication directory")
  if (staged / "prepared").is_file() and not (staged / "training.pt").exists():
    for name in (*_WEIGHT_FILES, _INTERVAL):
      source = staged / name
      if source.exists():
        source.replace(output / name)
  # Clear the commit marker before discarding any uncommitted staged weights.
  (staged / "prepared").unlink(missing_ok=True)
  # Remove the ownership marker last so an interrupted cleanup is repeatable.
  for path in staged.iterdir():
    if path.name != "staging":
      path.unlink()
  (staged / "staging").unlink(missing_ok=True)
  staged.rmdir()


@dataclass(frozen=True)
class EITTrainingCfg:
  validation_stride: int = 5
  validation_batch_size: int = 4
  posterior_save_stride: int = 1
  lambda_nll: float | None = None
  cov_num_windows: int = 32
  cov_horizon: int = 16
  cov_microbatch_size: int = 1
  cov_validation_windows: int = 8
  cov_validation_horizon: int = 16
  cov_fit_transition_jacobian_grad: bool = True
  max_episode_steps: int = 500
  store_compact_cov: bool = True

  def __post_init__(self):
    if type(self.store_compact_cov) is not bool:
      raise ValueError("store_compact_cov must be boolean")
    if type(self.cov_fit_transition_jacobian_grad) is not bool:
      raise ValueError("cov_fit_transition_jacobian_grad must be boolean")
    if self.lambda_nll is not None and (
      type(self.lambda_nll) not in (float, int)
      or not math.isfinite(self.lambda_nll)
      or self.lambda_nll < 0
    ):
      raise ValueError("lambda_nll must be finite and nonnegative")
    for name in (
      "max_episode_steps",
      "cov_num_windows",
      "cov_horizon",
      "cov_microbatch_size",
      "cov_validation_windows",
      "cov_validation_horizon",
    ):
      if type(getattr(self, name)) is not int or getattr(self, name) < 1:
        raise ValueError(f"{name} must be a positive integer")
    if type(self.validation_stride) is not int or self.validation_stride < 2:
      raise ValueError("validation_stride must be at least two")
    if type(self.validation_batch_size) is not int or self.validation_batch_size < 1:
      raise ValueError("validation_batch_size must be positive")
    if type(self.posterior_save_stride) is not int or self.posterior_save_stride < 1:
      raise ValueError("posterior_save_stride must be positive")


def saved_loop_config(checkpoint: dict) -> dict:
  """Read EIT loop settings from checkpoints written before or after full-batch normalization."""
  config = checkpoint["loop_config"].copy()
  config.pop("normalization_batch_size", None)
  if "lambda_nll" not in config:
    defaults = asdict(EITTrainingCfg())
    config.update(
      {k: v for k, v in defaults.items() if k.startswith("cov_") or k == "lambda_nll"}
    )
  config.setdefault("cov_fit_transition_jacobian_grad", True)
  # Historical training timeout was ten seconds at 50 Hz.
  config.setdefault("max_episode_steps", 500)
  # Checkpoints predating compact replay trained from the full posterior.
  config.setdefault("store_compact_cov", False)
  return config


def initialization_fingerprint(
  bundle: dict, *, include_model_revision: bool = True
) -> str:
  digest = hashlib.sha256()
  skip_revision_for = (
    None
    if include_model_revision
    else bundle.get("world_model", bundle).get("dynamics")
  )

  def hash_value(value):
    if isinstance(value, torch.Tensor):
      digest.update(str((value.dtype, tuple(value.shape))).encode())
      digest.update(value.detach().cpu().contiguous().numpy().tobytes())
    elif isinstance(value, dict):
      for name in sorted(value):
        if value is skip_revision_for and name == "model_revision":
          continue
        digest.update(name.encode())
        hash_value(value[name])
    elif isinstance(value, (tuple, list)):
      for item in value:
        hash_value(item)
    else:
      digest.update(json.dumps(value, sort_keys=True).encode())

  hash_value(bundle)
  return digest.hexdigest()


class EITTraining(BeliefModelTraining):
  """Train the model, actor and critic in separate, versioned phases."""

  cfg: EITTrainingCfg

  def __init__(
    self,
    runner: SuperMimicRunner,
    cfg: EITTrainingCfg | None = None,
    policy_cfg: BeliefPolicyLearnerCfg | None = None,
    *,
    policy_cuda_graphs: bool = False,
  ):
    if runner.replay_buffer.replay_mode != "full":
      raise ValueError("EIT policy starts require full replay")
    if (
      runner.cfg.estimator_inputs is None
      or not runner.cfg.estimator_inputs.local_control
    ):
      raise ValueError("EIT v7 training requires prop_kp, gt, mean or belief")
    if (
      runner.cfg.replay_ratio != 0
      and runner.replay_buffer.buffer_size < runner.cfg.mean.window_frames
    ):
      raise ValueError(
        f"buffer_size ({runner.replay_buffer.buffer_size}) must cover "
        f"mean.window_frames ({runner.cfg.mean.window_frames}) when training is enabled"
      )
    # Reuse all model-loop preconditions, then explicitly undo its fixed-actor mode.
    super().__init__(runner, cfg or EITTrainingCfg())
    if self.cfg.lambda_nll is not None:
      if (
        not runner.cfg.estimator_inputs.v8
        or runner.cfg.estimator_inputs.group not in ("mean", "belief")
      ):
        raise ValueError("lambda_nll requires v8 mean or belief")
      if (
        self.cfg.lambda_nll > 0
        and runner.cfg.replay_ratio != 0
        and runner.cfg.buffer_size <= self.cfg.cov_horizon
      ):
        raise ValueError("buffer_size must cover the covariance horizon plus one frame")
    runner.replay_buffer.posterior_cache = runner.prepare_posterior_cache(
      runner.replay_buffer, self.cfg.posterior_save_stride, self.cfg.store_compact_cov
    )
    runner.posterior_save_stride = self.cfg.posterior_save_stride
    runner.store_compact_cov = self.cfg.store_compact_cov
    self.continuous_collection = True
    actor = runner.policy_learner.actor
    actor.requires_grad_(True)
    inputs = runner.cfg.estimator_inputs
    assert inputs is not None
    parameter = next(actor.parameters())
    context_dim = runner._sim_context.output_dim
    critic = BeliefCritic(
      inputs.group if not inputs.unfiltered_policy else "mean",
      context_dim,
      runner.cfg.critic_hidden_dims,
      config=CriticInputConfig(
        group=inputs.group if not inputs.unfiltered_policy else "mean",
        policy_version=inputs.policy_version,
      ),
    )
    self._initial_critic_tail = None
    if inputs.unfiltered_policy:
      # Draw the same full critic for every method. Keep only the excluded
      # columns on CPU to allow a baseline to generate the shared bundle.
      with torch.random.fork_rng(devices=[]):
        baseline = BeliefCritic(
          inputs.group,
          context_dim,
          runner.cfg.critic_hidden_dims,
          config=CriticInputConfig(
            group=inputs.group, policy_version=inputs.policy_version
          ),
        )
      weights = critic.state_dict()
      first = weights["mlp.0.weight"]
      self._initial_critic_tail = first[:, baseline.input_dim :].clone()
      weights["mlp.0.weight"] = first[:, : baseline.input_dim]
      baseline.load_state_dict(weights)
      critic = baseline
    critic = critic.to(device=parameter.device, dtype=parameter.dtype)
    runner.wm_env.eit_critic = True
    runner.policy_learner = BeliefActorCriticPolicyLearner(
      actor,
      critic,
      runner.wm_env,
      policy_cfg or BeliefPolicyLearnerCfg(),
      runner.device,
      compile_kernels=getattr(runner, "compile_eit", False),
      cuda_graphs=policy_cuda_graphs,
    )
    self.initialization_digest: str | None = None
    self.collected_steps = self.update_groups = self.skipped_update_groups = 0
    self._posterior_normalized_until = 0
    self._last_metrics = None
    self._wandb_run = None
    mean = self.learner.mean_cfg
    self.should_train = Ratio(
      runner.env.num_envs
      * runner.cfg.replay_ratio
      / (mean.num_batches * mean.batch_size * mean.window_frames)
    )
    if not math.isfinite(self.should_train._ratio):
      raise ValueError("replay_ratio must be finite")
    if runner.cfg.cuda_graphs:
      raise ValueError("EIT does not support explicit learner CUDA graphs")

  @property
  def inputs(self) -> EITInputConfig:
    inputs = self.runner.cfg.estimator_inputs
    assert inputs is not None
    return inputs

  @property
  def policy(self) -> BeliefActorCriticPolicyLearner:
    return self.runner.policy_learner

  @torch.no_grad()
  def update_input_normalization(
    self, frames=None, policy_keys: torch.Tensor | None = None
  ) -> BeliefRolloutStart | None:
    """Normalize newly saved policy slots, independent of the model validation split."""
    timer = StreamTimer(self.runner.device)
    with timer.measure("posterior_cache_normalization_seconds"):
      starts = self._normalize_saved_posteriors(frames, policy_keys, timer)
      if frames is None:
        self._posterior_normalized_until = self.runner.replay_buffer.insert_count
    self._normalization_profile = timer.seconds()
    return starts

  def _normalize_saved_posteriors(self, frames, policy_keys, timer):
    env = self.runner.wm_env
    replay = self.runner.replay_buffer
    cache = replay.posterior_cache
    if cache is None:
      raise ValueError("EIT normalization requires posterior replay")
    with timer.measure("posterior_cache_read_seconds"):
      if frames is None:
        fresh_locations = cache.locations(
          replay, newest_count=replay.insert_count - self._posterior_normalized_until
        )
      else:
        locations = cache.locations(replay)
        selected = cache.frame_mask(replay, locations, frames)
        fresh_locations = tuple(index[selected] for index in locations)
      starts = (
        env.prepare_policy_starts(*policy_keys.unbind(dim=1))
        if policy_keys is not None and len(policy_keys)
        else None
      )
    count = len(fresh_locations[0])
    saved = cache.saved_ordinals(replay)
    available = replay.num_envs * len(saved)
    # Preserve the pre-fit revision. No replay slots change during the ensuing updates.
    self._normalization_revision = self.runner._dynamics.model_revision
    self._cache_counts = {
      "posterior_save_stride": cache.stride,
      "store_compact_cov": cache.store_compact_cov,
      "effective_posterior_count": available,
      "available_policy_starts": available,
      "normalization_samples": count,
    }
    if not count:
      return starts

    live = (
      self.actor.obs_normalizer,
      cast(_CudaGraphNormalization, self.actor.goal_normalizers["motion"]),
      *cast(BeliefCritic, self.policy.critic).normalizers(),
      *((self.actor.condition_normalizer,) if not self.inputs.v8 else ()),
    )
    staged = deepcopy(live)
    for module in staged:
      module.train()
    storage = replay._storage.select(
      *(("tracking_error",) if self.inputs.v8 else ()),
      "state",
      "actor_obs",
      "sim_ctx",
      "motion_time",
      "alignment_rotation",
      "alignment_translation",
    )
    rows, slots, pslots = fresh_locations
    try:
      with timer.measure("posterior_cache_read_seconds"):
        batch = cast(TensorDict, storage[rows, slots])
        posterior = (
          None
          if env.unfiltered_policy or self.inputs.v8
          else cache.read_belief(
            rows,
            pslots,
            batch["actor_obs"],
          ).to_actor_input()
        )
      values, invalid = self._normalization_inputs(batch, posterior)
      for module, value in zip(staged, values, strict=True):
        module.update(value)
      invalid["Non-finite actor or critic normalization statistics"] = ~torch.stack(
        [value.isfinite().all() for module in staged for value in module.buffers()]
      ).all()
      raise_if_invalid(invalid)
      for destination, source in zip(live, staged, strict=True):
        destination.load_state_dict(source.state_dict())
      return starts
    finally:
      env.clear_rollout()
      self.actor.eval()
      self.policy.critic.eval()

  def _normalization_inputs(self, batch, posterior):
    """Construct the fitted channels in actor/critic normalizer order."""
    env = self.runner.wm_env
    representation, motion = (
      cast(GenCoordRepresentation, env.representation),
      env.motion,
    )
    times = batch["motion_time"]
    end = motion.motion_ends[-1]
    invalid = {
      "Invalid normalization reference frame": ((times < 0) | (times >= end)).any()
    }
    # Keep the lookup in bounds while all input and staged-stat checks run on device.
    times = times.clamp_min(0).minimum(end - 1)
    state, sensor = batch["state"], batch["actor_obs"]
    alignment = EpisodeAlignment(
      batch["alignment_rotation"], batch["alignment_translation"]
    )
    invalid["Rotation must be a proper orthonormal matrix"] = ~rotation_valid(
      alignment.rotation
    ).all()
    invalid["Non-finite replay input to actor/critic normalization"] = ~torch.stack(
      [v.isfinite().all() for v in (state, sensor, alignment.translation)]
    ).all()
    reference = representation.reference_window(motion, times, alignment)
    aux = representation.extract_aux_state(state)
    rep = representation.represent(state)
    truth = LieState.from_rep(aux, rep)
    if self.inputs.v8:
      assert reference.local is not None
      # All fitted channels are already recorded frames or truth/reference.
      # Do not unpack posterior factors or re-project uncertainty for statistics.
      return (
        torch.cat((sensor, batch["tracking_error"]), -1),
        reference.local.goal,
        critic_state_features(truth),
        privileged_goal(truth, reference),
        sensor,
      ), invalid
    goal, condition, critic_goal, invalid_goals = build_actor_critic_goals_kernel(
      env.estimator_input_config, truth, posterior, reference, None, batch["sim_ctx"]
    )
    invalid["Non-finite local actor features"] = invalid_goals.any()
    return (
      sensor,
      goal,
      critic_state_features(truth),
      critic_goal,
      sensor,
      condition[..., :-29],
    ), invalid

  @property
  def _cache_budget(self):
    counts = self._cache_counts
    if "posterior_revision_gap_min" not in counts:
      lo = hi = 0
      mean = 0.0
      replay = self.runner.replay_buffer
      cache = replay.posterior_cache
      assert cache is not None
      saved = cache.saved_ordinals(replay)
      if saved:
        # Revisions are shared by all environments. Scan only on a reported update.
        slots = (
          torch.arange(saved.start, saved.stop, device=replay.device) % cache.capacity
        )
        revisions = cast(torch.Tensor, cache.storage["posterior_revision"])
        gaps = self._normalization_revision - revisions[0, slots]
        lo, hi = torch.stack(gaps.aminmax()).tolist()
        mean = gaps.float().mean().item()
      counts.update(
        **cache.storage_bytes(),
        episode_head_storage_bytes=replay.episode_head_storage_bytes,
        main_replay_storage_bytes=sum(
          t.numel() * t.element_size()
          for t in cast(Iterable[torch.Tensor], replay._storage.values())
        ),
        posterior_revision_gap_min=lo,
        posterior_revision_gap_max=hi,
        posterior_revision_gap_mean=mean,
      )
    return counts

  def policy_episode_ids(self) -> list[int]:
    """Include all retained episodes, including model validation and singletons."""
    return list(self.runner.replay_buffer.training_episode_lengths())

  def _update_policy(self) -> dict:
    runner = self.runner
    actor_before, critic_before = self.policy.actor_steps, self.policy.critic_steps
    with runner._dynamics.readonly(), runner.wm_env.readonly_policy_motion():
      starts = self.policy.sample_starts()
      policy_logs = self.policy.update_prepared(starts)
    self._policy_profile = self.policy.last_profile.copy()
    self._policy_budget = {
      **getattr(self, "_cache_budget", {}),
      "actor_updates": self.policy.actor_steps - actor_before,
      "critic_updates": self.policy.critic_steps - critic_before,
      "policy_starts_drawn": len(starts),
      "imagined_steps": float(policy_logs["Policy/valid_steps"])
      * self.policy.cfg.num_batches,
      "survival_weighted_imagined_steps": float(
        policy_logs["Policy/survival_weighted_steps"]
      )
      * self.policy.cfg.num_batches,
      "policy_n": self.policy.cfg.batch_size,
      "policy_k": self.policy.cfg.num_samples,
      "policy_h": self.policy.cfg.horizon,
      "policy_microbatch": self.policy.cfg.microbatch_size,
    }
    runner.wm_env.clear_rollout()
    return {
      "critic_version": parameter_digest(self.policy.critic),
      "policy": policy_metrics_for_json(policy_logs),
    }

  def state_dict(self) -> dict:
    state = super().state_dict()
    sampler = getattr(self.runner, "_sampler", None)
    state.update(
      stage="policy",
      collected_steps=self.collected_steps,
      skipped_update_groups=self.skipped_update_groups,
      scheduler=self.should_train.state_dict(),
      return_sampler=sampler.state_dict() if sampler is not None else None,
      wandb_run=self._wandb_run,
      version=(
        EIT_V8_POLICY_TRAINING_VERSION
        if self.inputs.v8
        else EIT_POLICY_TRAINING_VERSION
      ),
      posterior_replay_protocol=COMPACT_POSTERIOR_REPLAY_VERSION
      if self.cfg.store_compact_cov
      else POSTERIOR_REPLAY_VERSION,
      model_revision=self.runner._dynamics.model_revision,
      critic=deepcopy(self.policy.critic.checkpoint()),
      policy=deepcopy(self.policy.state_dict()),
      policy_config=asdict(self.policy.cfg),
      initialization_digest=self.initialization_digest,
      actor_version=parameter_digest(self.actor),
      critic_version=parameter_digest(self.policy.critic),
    )
    if self.inputs.v8:
      state["collection_rng"] = self.runner.collection_observations.state_dict()
    return state

  @staticmethod
  def _check_checkpoint_version(state: dict) -> None:
    validate_eit_checkpoint_contract(state, stage="policy")
    if state["runner_config"]["estimator_inputs"]["group"] not in LOCAL_METHODS:
      raise ValueError("EIT v7 training requires prop_kp, gt, mean or belief")

  def load_state_dict(self, state: dict) -> None:
    self._check_checkpoint_version(state)
    if self.inputs.v8:
      self.runner.collection_observations.validate_state_dict(
        state.get("collection_rng")
      )
    scheduler = deepcopy(self.should_train)
    scheduler.load_state_dict(state.get("scheduler"))
    for name in ("collected_steps", "skipped_update_groups"):
      if type(state.get(name)) is not int or state[name] < 0:
        raise ValueError(f"Invalid checkpoint {name}")
    if state["collected_steps"] * self.runner.env.num_envs != state["collected_frames"]:
      raise ValueError("Checkpoint collection counters disagree")
    if scheduler._prev is not None and scheduler._prev > state["collected_steps"]:
      raise ValueError("Scheduler is ahead of collection")
    sampler = getattr(self.runner, "_sampler", None)
    if (sampler is None) != (state.get("return_sampler") is None):
      raise ValueError("Checkpoint ReturnSampler configuration mismatch")
    if sampler is not None:
      deepcopy(sampler).load_state_dict(state["return_sampler"])
    if not self.policy.cfg.matches_checkpoint(state.get("policy_config")):
      raise ValueError("EIT policy configuration mismatch")
    candidate_critic = deepcopy(self.policy.critic)
    candidate_critic.load_checkpoint(state["critic"])
    candidate_actor = deepcopy(self.actor)
    load_actor_checkpoint(candidate_actor, self.runner.cfg, state["actor"])
    if parameter_digest(candidate_actor) != state.get(
      "actor_version"
    ) or parameter_digest(candidate_critic) != state.get("critic_version"):
      raise ValueError("EIT actor/critic fingerprint mismatch")
    initialization = state.get("initialization_digest")
    if initialization is not None and (
      not isinstance(initialization, str) or len(initialization) != 64
    ):
      raise ValueError("Invalid initialization digest")
    # Validate policy optimizers against the checkpoint's model before touching
    # the active model; the candidate environment is shallow, with a private model.
    from copy import copy

    candidate_env = copy(self.runner.wm_env)
    candidate_wm = deepcopy(self.runner._wm)
    candidate_wm.load_bundle(state["world_model"])
    candidate_env.dynamics = candidate_wm.dynamics
    candidate_policy = BeliefActorCriticPolicyLearner(
      candidate_actor,
      candidate_critic,
      candidate_env,
      self.policy.cfg,
      self.runner.device,
    )
    candidate_policy.load_state_dict(state["policy"])
    # Release the policy preflight copies before the model loader creates its own.
    del candidate_policy, candidate_env, candidate_wm, candidate_actor, candidate_critic
    # The inherited loader preflights model, model optimizer, actor, metadata and
    # RNG before any mutation. All additional EIT components passed above.
    loop_config = saved_loop_config(state)
    saved_cfg = replace(
      self.cfg,
      posterior_save_stride=loop_config["posterior_save_stride"],
      store_compact_cov=loop_config["store_compact_cov"],
    )
    old_cfg = self.cfg
    old_stride, old_compact = (
      self.runner.posterior_save_stride,
      self.runner.store_compact_cov,
    )
    try:
      self.cfg = saved_cfg
      self.runner.posterior_save_stride = saved_cfg.posterior_save_stride
      self.runner.store_compact_cov = saved_cfg.store_compact_cov
      super().load_state_dict(dict(state, loop_config=loop_config))
    except Exception:
      self.cfg = old_cfg
      self.runner.posterior_save_stride, self.runner.store_compact_cov = (
        old_stride,
        old_compact,
      )
      raise
    self.policy.critic.load_checkpoint(state["critic"])
    self.policy.load_state_dict(state["policy"])
    self.initialization_digest = initialization
    self.should_train = scheduler
    self.collected_steps = state["collected_steps"]
    self.skipped_update_groups = state["skipped_update_groups"]
    self._posterior_normalized_until = 0
    self._last_metrics = state.get("last_metrics")
    self._wandb_run = state.get("wandb_run")
    self.actor.eval().requires_grad_(True)
    self.policy.critic.eval().requires_grad_(True)

  def _restart_after_restore(self, state):
    if self.inputs.v8:
      self.runner.collection_observations.load_state_dict(state["collection_rng"])
    sampler = getattr(self.runner, "_sampler", None)
    if sampler is not None:
      sampler.load_state_dict(state["return_sampler"])
      self.runner.motion_cmd.set_sampling_distribution(sampler.weights)
    self.refresh_collection()

  def run_round(self, *args, **kwargs):
    raise TypeError("EIT uses run_step() or run(max_iterations, output)")

  @staticmethod
  def _repair_logs(output, state):
    """Keep committed step records, preserving torn/ahead bytes for inspection."""
    interval_path = output / _INTERVAL
    if interval_path.is_symlink():
      raise ValueError("Training interval record must be local")
    interval = json.loads(interval_path.read_bytes()) if interval_path.exists() else {}
    for name in ("metrics.jsonl", "profiling.jsonl"):
      pending = interval.get(name)
      if pending is not None and pending.get("step") != state["collected_steps"] - 1:
        raise ValueError("Training interval record disagrees with checkpoint")
      path = output / name
      if path.is_symlink():
        raise ValueError("Training logs must be local files")
      previous = -1
      if path.exists():
        with path.open("r+b") as stream:
          end = 0
          for line in stream:
            if not line.endswith(b"\n"):
              break
            row = json.loads(line)
            step = row.get("step")
            if type(step) is not int or step <= previous:
              raise ValueError("Training log step order is invalid")
            if step >= state["collected_steps"]:
              break
            end += len(line)
            previous = step
          stream.seek(end)
          tail = stream.read()
          if tail:
            archive = path.with_name(
              f"{name}.interrupted.{hashlib.sha256(tail).hexdigest()}"
            )
            if archive.is_symlink():
              raise ValueError("Training recovery archive must be local")
            archive.write_bytes(tail)
            stream.truncate(end)
      if pending is not None and previous < pending["step"]:
        # The logger may not have appended either row before interruption. Each
        # file is repaired independently so a crash between appends is retryable.
        with path.open("a") as stream:
          stream.write(json.dumps(pending, allow_nan=False) + "\n")

  @classmethod
  def reconcile_output(cls, output, *, validate_state=None):
    output = Path(output).resolve()
    checkpoint, lock = output / "training.pt", output / ".belief-training.lock"
    if any(
      p.is_symlink()
      for p in (
        checkpoint,
        lock,
        output / _INTERVAL,
        *(output / n for n in _WEIGHT_FILES),
      )
    ):
      raise ValueError("Training recovery requires local files")
    with FileLock(lock, timeout=0):
      state = torch.load(checkpoint, map_location="cpu", weights_only=True)
      cls._check_checkpoint_version(state)
      if validate_state is not None:
        validate_state(state)
      _finish_publication(output)
      # Before staged publication, a failed save could leave weights from an
      # uncommitted step. Install the authoritative copies once for legacy sets.
      if not (output / _INTERVAL).exists() and any(
        (output / name).exists() for name in _WEIGHT_FILES
      ):
        staged = output / _PUBLICATION
        staged.mkdir()
        try:
          (staged / "staging").touch()
          for name in _WEIGHT_FILES:
            torch.save(state[Path(name).stem], staged / name)
          (staged / _INTERVAL).write_text("{}")
          (staged / "prepared").touch()
        finally:
          _finish_publication(output)
      cls._repair_logs(output, state)
      return {
        "collected_steps": state["collected_steps"],
        "collected_frames": state["collected_frames"],
        "checkpoint_sha256": file_sha256(checkpoint),
      }

  def run_step(self) -> dict:
    """One physical collection step and every group due under the common Ratio."""
    runner, learner = self.runner, self.learner
    timer = StreamTimer(runner.device)
    if not self._ready:
      self.refresh_collection()
    with timer.measure("physical_collection_seconds"):
      runner.step()
    step = self.collected_steps
    self.collected_steps += 1
    self.collected_frames += runner.env.num_envs
    # Count new physical inputs exactly once, including during warmup and steps
    # with zero training groups. Multiple groups below see frozen normalization.
    with timer.measure("model_normalization_seconds"):
      fresh = cast(TensorDict, self._fresh_training_frames(1, ("state", "action")))
      if len(fresh):
        learner.update_normalization(fresh["state"], fresh["action"])
    self.update_input_normalization()
    due = self.should_train(step)
    logs = []
    update_seconds = {}
    if due:
      runner.finish_collection_round()
      lengths = runner.replay_buffer.training_episode_lengths()
      train_ids = [e for e in lengths if e % self.cfg.validation_stride]
      valid_ids = [e for e in lengths if not e % self.cfg.validation_stride]
      sweep = self.cfg if self.cfg.lambda_nll is not None else None
      fit_starts = learner.fit_starts(runner.replay_buffer, train_ids, valid_ids, sweep)
      fit_options = {}
      if sweep is not None:
        fit_options["covariance_sweep"] = sweep
        if sweep.lambda_nll > 0:
          fit_options.update(
            estimator=runner.posterior_provider.estimator,
            heading_std=runner.cfg.heading_std,
          )
      ready = bool(
        len(fit_starts[0])
        and len(fit_starts[2])
        and self._cache_counts["available_policy_starts"]
      )
      if not ready:
        self.skipped_update_groups += due
      else:
        for _ in range(due):
          with timer.measure("world_model_seconds"):
            train, validation = learner.fit(
              runner.replay_buffer,
              train_ids,
              valid_ids,
              fresh[:0],
              self.cfg.validation_batch_size,
              fit_starts=fit_starts,
              **fit_options,
            )
          for name, seconds in learner.last_profile.items():
            update_seconds[name] = update_seconds.get(name, 0.0) + seconds
          with timer.measure("policy_seconds"):
            policy = self._update_policy()
          for name, seconds in self._policy_profile.items():
            update_seconds[name] = update_seconds.get(name, 0.0) + seconds
          self.update_groups += 1
          logs.append(
            {
              "train": train,
              "validation": validation,
              **policy,
              "budget": {
                **self._policy_budget,
                "mean_updates": train["mean_updates"],
                "covariance_updates": train["cov_updates"],
                **(
                  {
                    "available_training_pairs": train["cov_pairs"],
                    "available_validation_pairs": validation["cov_pairs"],
                  }
                  if "cov_pairs" in train
                  else {
                    "available_cov_training_windows": train["available_cov_windows"],
                    "available_cov_validation_windows": validation[
                      "available_cov_windows"
                    ],
                  }
                ),
                "covariance_pair_draws": train["cov_pair_draws"],
                "covariance_validation_draws": validation["cov_pair_draws"],
                **(
                  {
                    "covariance_window_draws": train["cov_window_draws"],
                    "covariance_validation_window_draws": validation[
                      "cov_window_draws"
                    ],
                  }
                  if sweep is not None
                  else {}
                ),
                "mean_windows": train["mean_windows"],
                "available_training_windows": train["available_mean_windows"],
              },
            }
          )
    metrics = {
      "step": step,
      "collected_steps": self.collected_steps,
      "collected_frames": self.collected_frames,
      "update_groups": self.update_groups,
      "skipped_update_groups": self.skipped_update_groups,
      "mean_steps": learner.mean_steps,
      "cov_steps": learner.cov_steps,
      "actor_steps": self.policy.actor_steps,
      "critic_steps": self.policy.critic_steps,
      "groups_this_step": len(logs),
      "updates": logs,
      "normalization_samples": self._cache_counts["normalization_samples"],
      "profiling": {
        "seconds": {**timer.seconds(), **update_seconds, **self._normalization_profile},
        "runtime": runtime_metadata(next(self.actor.parameters()), synchronize=False)
        | {"policy_cuda_graph": self.policy.graph_status},
      },
    }
    json.dumps(metrics, allow_nan=False)
    self._last_metrics = metrics
    self.last_profile = metrics["profiling"]
    return metrics

  def save(self, path: Path, *, metrics: dict | None = None) -> None:
    super().save(path, metrics=self._last_metrics if metrics is None else metrics)

  def run(self, max_iterations: int, output: Path, *, resume: Path | None = None):
    """Collect to a cumulative target, using common W&B, Logger and weight files."""
    if type(max_iterations) is not int or max_iterations < 0:
      raise ValueError("max_iterations must be nonnegative")
    runner = self.runner
    for name in ("save_interval", "log_interval"):
      if type(getattr(runner.cfg, name)) is not int or getattr(runner.cfg, name) < 1:
        raise ValueError(f"{name} must be positive")
    os.environ.setdefault("WANDB_MODE", "offline")
    if os.environ["WANDB_MODE"] not in ("offline", "disabled"):
      raise ValueError("EIT supports WANDB_MODE=offline or disabled")
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    checkpoint = output / "training.pt"
    lock = output / ".belief-training.lock"
    initializing = output / _INITIALIZING
    protected = (
      checkpoint,
      lock,
      initializing,
      *(
        output / name
        for name in (
          "metrics.jsonl",
          "profiling.jsonl",
          _PUBLICATION,
          _INTERVAL,
          "world_model.pt",
          "actor.pt",
          "critic.pt",
        )
      ),
    )
    if any(path.is_symlink() for path in protected):
      raise ValueError("Training output requires local files")
    with FileLock(lock, timeout=0):
      entries = set(output.iterdir()) - {lock}
      occupied = bool(entries)
      source = Path(resume).resolve() if resume is not None else self._output_checkpoint
      # Only a previously empty output claimed before W&B initialization can be
      # retried without a checkpoint. Preserve SDK offline runs across attempts.
      abandoned_initial = (
        not checkpoint.exists()
        and initializing.is_file()
        and initializing.stat().st_size == 0
        and all(
          p.name in (_PUBLICATION, "wandb", "wandb-data", "wandb-cache")
          and p.is_dir()
          and not p.is_symlink()
          for p in entries - {initializing}
        )
      )
      if (
        occupied
        and not abandoned_initial
        and (source != checkpoint or not checkpoint.is_file())
      ):
        raise ValueError(
          "Nonempty output requires resuming its own current training.pt"
        )
      if resume is not None:
        self.load_state_dict(
          torch.load(resume, map_location=runner.device, weights_only=True)
        )

      elif occupied and not abandoned_initial:
        saved = torch.load(checkpoint, map_location=runner.device, weights_only=True)
        if (
          saved["collected_steps"] != self.collected_steps
          or saved["learner"]["model_version"] != runner._dynamics.model_version
          or saved["actor_version"] != parameter_digest(self.actor)
          or saved["critic_version"] != parameter_digest(self.policy.critic)
        ):
          raise ValueError("Active training state differs from the output checkpoint")
      if max_iterations < self.collected_steps:
        raise ValueError("max_iterations is below the restored cumulative step")
      if occupied:
        _finish_publication(output)
      if checkpoint.is_file():
        self._repair_logs(output, {"collected_steps": self.collected_steps})
        initializing.unlink(missing_ok=True)
      elif not abandoned_initial:
        initializing.touch(exist_ok=False)
      runner.cfg.max_iterations = max_iterations
      self._output_checkpoint = checkpoint
      provenance = {
        "source_checkpoint": str(source) if source is not None else None,
        "starting_collected_steps": self.collected_steps,
        "starting_collected_frames": self.collected_frames,
        "parent_run": self._wandb_run,
      }
      os.environ.setdefault("WANDB_CACHE_DIR", str(output / "wandb-cache"))
      os.environ.setdefault("WANDB_DATA_DIR", str(output / "wandb-data"))
      try:
        runner._init_wandb(
          output,
          extra_config={
            "continuation": provenance,
            "eit_loop": asdict(self.cfg),
            "eit_policy": asdict(self.policy.cfg),
          },
          fresh_run=True,
        )
      except Exception:
        # A failed SDK initialization may already have created log files. Leave
        # a resumable initial state instead of an occupied, unrecoverable output.
        try:
          if not checkpoint.exists():
            staged = output / _PUBLICATION
            staged.mkdir()
            try:
              (staged / "staging").touch()
              runner.save_weights(staged)
              self.save(staged / "training.pt")
              (staged / _INTERVAL).write_text("{}")
              (staged / "prepared").touch()
              (staged / "training.pt").replace(checkpoint)
              initializing.unlink()
            finally:
              _finish_publication(output)
        finally:
          runner._cleanup()
        raise
      run = wandb.run
      assert run is not None
      self._wandb_run = {"id": run.id, "name": run.name, "project": run.project}
      runner.logger.tot_timesteps = self.collected_frames
      runtime_metadata(next(self.actor.parameters()), reset_peak=True)
      upload = None
      last_saved = None
      collected = 0
      seconds, budget, latest = {}, {}, {}
      training_peaks = {}
      history = []
      log_count = 0
      interval = runner.cfg.log_interval
      total_logs = 0
      if max_iterations > self.collected_steps:
        total_logs = (
          (max_iterations - 1) // interval
          - (self.collected_steps - 1) // interval
          + int((max_iterations - 1) % interval != 0)
        )
      mean_loss_keys = tuple(
        f"Loss/{name}" for name in ("state", *self.learner.mean.loss_group_weights)
      )
      console_keys = (
        *mean_loss_keys,
        "Policy/reward",
        "Policy/grad_norm",
        "Policy/value_function",
      )

      def publish():
        nonlocal upload, last_saved
        key = (self.collected_steps, self.update_groups)
        if key == last_saved:
          return
        if upload is not None:
          upload.result()  # Finish staging the previous file versions before overwrite.
        timer = PhaseTimer(runner.device)
        staged = output / _PUBLICATION
        staged.mkdir()
        try:
          (staged / "staging").touch()
          with timer.measure("checkpoint_save_seconds"):
            runner.save_weights(staged)
            self.save(staged / "training.pt")
          reference_seconds = self._last_checkpoint_hook_seconds
          if reference_seconds:
            seconds["resume_reference_seconds"] = (
              seconds.get("resume_reference_seconds", 0.0) + reference_seconds
            )
            # The disposable reference execution resets CUDA's peak counters.
            # Keep the preceding training high-water marks across that reset.
            assert self._checkpoint_hook_runtime_before is not None
            for name in ("cuda_peak_allocated_bytes", "cuda_peak_reserved_bytes"):
              peak = self._checkpoint_hook_runtime_before[name]
              if peak is not None:
                training_peaks[name] = max(peak, training_peaks.get(name, 0))
          seconds["checkpoint_save_seconds"] = (
            seconds.get("checkpoint_save_seconds", 0.0)
            + timer.seconds["checkpoint_save_seconds"]
            - reference_seconds
          )
          if collected:
            rows = log_rows(self.collected_steps - 1)
            (staged / _INTERVAL).write_text(json.dumps(rows, allow_nan=False))
          elif not (output / _INTERVAL).exists():
            (staged / _INTERVAL).write_text("{}")
          (staged / "prepared").touch()
          (staged / "training.pt").replace(checkpoint)
        finally:
          _finish_publication(output)
        initializing.unlink(missing_ok=True)
        paths = [str(output / name) for name in _WEIGHT_FILES]
        upload = uploader.submit(
          log_model_artifact,
          [*paths, str(checkpoint)],
          run=run,
          metadata={
            "collected_steps": self.collected_steps,
            "collected_frames": self.collected_frames,
            "update_groups": self.update_groups,
          },
        )
        last_saved = key

      def log_rows(step):
        counters = {
          "Counters/" + name: getattr(self, name)
          for name in (
            "collected_steps",
            "collected_frames",
            "update_groups",
            "skipped_update_groups",
          )
        }
        counters.update(
          {
            "Counters/" + name: value
            for name, value in (
              ("mean_updates", self.learner.mean_steps),
              ("covariance_updates", self.learner.cov_steps),
              ("actor_updates", self.policy.actor_steps),
              ("critic_updates", self.policy.critic_steps),
            )
          }
        )
        losses = {
          **latest,
          **counters,
          **{"Budget/" + k: v for k, v in budget.items()},
          **{"Perf/" + k: v for k, v in seconds.items()},
        }
        if runner.cfg.estimator_inputs.v8:
          packet_skips, filter_skips = (
            runner.collection_observations.heading_skips.tolist()
          )
          losses["Collection/heading_packets_skipped"] = packet_skips
          losses["Collection/heading_corrections_skipped"] = filter_skips
        # Keep original EIT diagnostics for reports and checkpoint log recovery.
        for key in mean_loss_keys:
          source = "Model/" + key
          if source in losses:
            losses[key] = losses[source]
        for key, source in (
          ("Policy/grad_norm", "Grad/actor_norm"),
          ("Policy/value_function", "Policy/critic_loss"),
        ):
          if source in losses:
            losses[key] = losses[source]
        if "Policy/return" in losses:
          losses["Policy/reward"] = losses["Policy/return"] / (
            self.policy.cfg.horizon * runner.wm_env.representation.dt
          )
        runtime = runtime_metadata(next(self.actor.parameters()))
        runtime["policy_cuda_graph"] = self.policy.graph_status
        runtime["eit_execution"] = "eager"
        if getattr(runner, "compile_eit", False):
          from torch._dynamo.utils import calculate_time_spent, counters

          runtime["eit_execution"] = "inductor"
          runtime["compile_seconds_total"] = calculate_time_spent()["total_wall_time"]
          runtime["compiled_graphs_total"] = counters["stats"]["unique_graphs"]
        for name, peak in training_peaks.items():
          runtime[name] = max(runtime[name], peak)
        losses.update(
          {
            "Perf/" + k: v
            for k, v in runtime.items()
            if k.startswith("cuda_peak") and v is not None
          }
        )
        return {
          "metrics.jsonl": {"step": step, **losses},
          "profiling.jsonl": {"step": step, "seconds": seconds, "runtime": runtime},
        }

      def log(step):
        nonlocal collected, log_count
        rows = log_rows(step)
        row = rows["metrics.jsonl"]
        runner.logger.log(
          it=log_count,
          total_it=total_logs,
          collect_time=seconds.get("physical_collection_seconds", 0.0),
          wm_learn_time=seconds.get("world_model_seconds", 0.0),
          policy_learn_time=seconds.get("policy_seconds", 0.0),
          loss_dict={k: v for k, v in row.items() if k != "step"},
          num_collected_steps=collected,
          console_keys=console_keys,
        )
        for name, record in rows.items():
          with (output / name).open("a") as stream:
            stream.write(json.dumps(record, allow_nan=False) + "\n")
        history.append(row)
        log_count += 1
        collected = 0
        seconds.clear()
        budget.clear()
        if runner.cfg.estimator_inputs.v8:
          runner.collection_observations.heading_skips.zero_()

      try:
        with ThreadPoolExecutor(max_workers=1) as uploader:
          publish()
          for step in range(self.collected_steps, max_iterations):
            metrics = self.run_step()
            collected += runner.env.num_envs
            for name, value in metrics["profiling"]["seconds"].items():
              seconds[name] = seconds.get(name, 0.0) + value
            for update in metrics["updates"]:
              # A held-out metric belongs only to the update that scored it.
              for key in tuple(latest):
                if key.startswith("ModelValidation/"):
                  del latest[key]
              for section, prefix in (
                ("train", "Model/"),
                ("validation", "ModelValidation/"),
                ("policy", ""),
              ):
                latest.update(
                  {prefix + k: v for k, v in update[section].items() if v is not None}
                )
              for name, value in update["budget"].items():
                if name in (
                  "mean_updates",
                  "covariance_updates",
                  "actor_updates",
                  "critic_updates",
                  "covariance_pair_draws",
                  "covariance_validation_draws",
                  "covariance_window_draws",
                  "covariance_validation_window_draws",
                  "mean_windows",
                  "policy_starts_drawn",
                  "imagined_steps",
                  "survival_weighted_imagined_steps",
                ):
                  budget[name] = budget.get(name, 0) + value
                else:
                  latest["Budget/" + name] = value
            budget["normalization_samples"] = (
              budget.get("normalization_samples", 0) + metrics["normalization_samples"]
            )
            if step % runner.cfg.save_interval == 0 or step == max_iterations - 1:
              publish()
            if step % runner.cfg.log_interval == 0:
              log(step)
          publish()
          if collected:
            log(self.collected_steps - 1)
          if upload is not None:
            upload.result()
      finally:
        runner._cleanup()
      return history

  def initialization_bundle(self) -> dict:
    """Export all method contracts from the common actor and full critic draw."""
    if (
      self.update_groups
      or self.learner.mean_steps
      or self.learner.cov_steps
      or self.policy.actor_steps
      or self.policy.critic_steps
    ):
      raise ValueError("Common initialization can only be exported before training")
    runner = self.runner
    actors, critics = {}, {}
    full = self.policy.critic.checkpoint()
    first = full["state_dict"]["mlp.0.weight"]
    if self._initial_critic_tail is not None:
      first = torch.cat((first, self._initial_critic_tail.to(first)), dim=1)
    groups = ("gt", "mean", "belief") if self.inputs.v8 else LOCAL_METHODS
    for group in groups:
      inputs = replace(self.inputs, group=group, residual_actor=False)
      actors[group] = deepcopy(
        actor_checkpoint(self.actor, replace(runner.cfg, estimator_inputs=inputs))
      )
      critic = deepcopy(full)
      config = CriticInputConfig(group=group, policy_version=inputs.policy_version)
      width = config.input_dim(runner._sim_context.output_dim)
      critic["contract"].update(config=config.to_dict(), input_dim=width)
      critic["state_dict"]["mlp.0.weight"] = first[:, :width].contiguous().clone()
      critics[group] = critic
    world_model = deepcopy(runner._wm.bundle())
    world_model["dynamics"].pop("model_revision", None)
    return {
      "version": (
        EIT_V8_INITIALIZATION_VERSION if self.inputs.v8 else EIT_INITIALIZATION_VERSION
      ),
      "generation_group": runner.cfg.estimator_inputs.group,
      "generation_seed": self.training_seed,
      "world_model": world_model,
      "actors": actors,
      "critics": critics,
    }

  def load_initialization(self, bundle: dict) -> None:
    if (
      self.update_groups
      or self.learner.mean_steps
      or self.learner.cov_steps
      or self.policy.actor_steps
      or self.policy.critic_steps
    ):
      raise ValueError("Initialization cannot replace an active training run")
    version = bundle.get("version")
    if self.inputs.v8:
      if version != EIT_V8_INITIALIZATION_VERSION:
        raise ValueError("v8 requires v8 shared initialization")
      groups = ("gt", "mean", "belief")
    elif version == EIT_INITIALIZATION_VERSION:
      groups = LOCAL_METHODS
    elif version == LEGACY_INITIALIZATION_VERSION:
      groups = ("mean", "belief")
      if self.runner.cfg.estimator_inputs.group in BASELINES:
        raise ValueError(
          "Baseline training requires a four-method initialization bundle"
        )
    else:
      raise ValueError("Unsupported EIT initialization")
    if bundle.get("generation_seed") not in (None, self.training_seed):
      raise ValueError("Initialization seed differs from the training seed")
    runner = self.runner
    group = runner.cfg.estimator_inputs.group
    wm = deepcopy(runner._wm)
    wm.load_bundle(bundle["world_model"])
    if (
      wm.filter_config != runner.cfg.filter_config
      or wm.initial_prior != runner.cfg.initial_prior
      or wm.representation.measurement_config
      != runner.cfg.estimator_inputs.measurement_noise
    ):
      raise ValueError(
        "Initialization estimator settings disagree with runner configuration"
      )
    if set(bundle.get("actors", {})) != set(groups) or set(
      bundle.get("critics", {})
    ) != set(groups):
      raise ValueError(
        f"Common initialization requires actors and critics for {groups}"
      )
    device = torch.device(runner.device)
    devices = (
      [device.index if device.index is not None else torch.cuda.current_device()]
      if device.type == "cuda"
      else []
    )
    # Constructors draw fresh weights; preserve caller RNG even on failed preflight.
    with torch.random.fork_rng(devices=devices):
      for key in groups:
        config = replace(runner.cfg, estimator_inputs=replace(self.inputs, group=key))
        actor = build_actor(config, wm, runner.device).to(next(self.actor.parameters()))
        init_config = replace(
          config,
          estimator_inputs=replace(config.estimator_inputs, residual_actor=False),
        )
        load_actor_checkpoint(actor, init_config, bundle["actors"][key])
        critic = BeliefCritic(
          key,
          runner._sim_context.output_dim,
          runner.cfg.critic_hidden_dims,
          config=CriticInputConfig(
            group=key, policy_version=self.inputs.policy_version
          ),
        ).to(next(self.actor.parameters()))
        critic.load_checkpoint(bundle["critics"][key])
    # Hash every group's weights/config and the context, before mutating anything.
    identity = initialization_fingerprint(bundle)
    runner._wm.load_bundle(bundle["world_model"])
    init_config = replace(
      runner.cfg,
      estimator_inputs=replace(self.inputs, residual_actor=False),
    )
    load_actor_checkpoint(self.actor, init_config, bundle["actors"][group])
    self.policy.critic.load_checkpoint(bundle["critics"][group])
    if group in BASELINES:
      full_weight = bundle["critics"]["mean"]["state_dict"]["mlp.0.weight"]
      self._initial_critic_tail = (
        full_weight[:, self.policy.critic.input_dim :]
        .detach()
        .to(device="cpu", copy=True)
      )
    self.initialization_digest = identity
    runner.wm_env.clear_rollout()
    self._ready = False
