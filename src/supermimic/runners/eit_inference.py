"""Shared online EIT policy adapter for tracking evaluation and playback.

The caller owns physics and reset scheduling. This adapter owns one measured
frame, its history and the corresponding posterior; it has no replay or learner.
"""

from __future__ import annotations

import hashlib
from collections.abc import Callable
from contextlib import AbstractContextManager, nullcontext
from dataclasses import replace
from pathlib import Path

import torch
from tensordict import TensorDict

from supermimic.belief_provider import BeliefProvider, PreparedBelief
from supermimic.collection_observations import CollectionObservations
from supermimic.estimator import LieBeliefFilter
from supermimic.estimator_inputs import build_actor_features, v8_tracking_frame
from supermimic.measurement_frequency import study_noise
from supermimic.runners.run_config import (
  load_runner_cfg,
  validate_eit_checkpoint_contract,
)
from supermimic.runners.supermimic_runner import (
  SuperMimicRunnerCfg,
  WorldModel,
  build_actor,
  build_world_model,
  load_actor_checkpoint,
)
from supermimic.tasks.task_spec import build_actor_obs_td
from supermimic.utils.helpers import normalized_action_limits
from supermimic.utils.lie_state import LieState


def load_hashed_checkpoint(path: Path, device):
  """Hash and decode one file descriptor so atomic replacement cannot mix versions."""
  with Path(path).open("rb") as stream:
    digest = hashlib.file_digest(stream, "sha256").hexdigest()
    stream.seek(0)
    return torch.load(stream, map_location=device, weights_only=True), digest


def evaluation_config(saved: dict, study=None) -> SuperMimicRunnerCfg:
  """Decode a complete EIT checkpoint without importing training state."""
  validate_eit_checkpoint_contract(saved)
  cfg = load_runner_cfg({"runner_cfg": saved["runner_config"]})
  if cfg.estimator_inputs is None or cfg.process_noise is None:
    raise ValueError("EIT evaluation requires estimator inputs and process noise")
  cfg.estimator_inputs = replace(cfg.estimator_inputs, mode="eval")
  noise = study_noise(study or {})
  cfg.heading_std = tuple(noise["heading_std"])
  cfg.xy_std = tuple(noise["xy_std"])
  cfg.policy.noise = 0.0
  cfg.wandb_run_path = None
  cfg.cuda_graphs = False
  cfg.validate_estimator_inputs()
  return cfg


def load_evaluation_models(env, cfg, saved: dict, device: str):
  """Build private inference models using the existing versioned loaders.

  As with ``build_world_model``, environment construction/shape discovery resets
  physics. Call the adapter's reset after the final evaluation reset or clip seek.
  Motion identity is deliberately not a weight compatibility constraint here.
  """
  validate_eit_checkpoint_contract(saved)
  if cfg.estimator_inputs is None or cfg.estimator_inputs.mode != "eval":
    raise ValueError("Evaluation models require estimator_inputs.mode='eval'")
  wm = build_world_model(cfg, env, device)
  wm.load_bundle(saved["world_model"])
  if (
    wm.filter_config != cfg.filter_config
    or wm.initial_prior != cfg.initial_prior
    or wm.representation.measurement_config != cfg.estimator_inputs.measurement_noise
  ):
    raise ValueError("Checkpoint estimator settings disagree with runner configuration")
  actor = build_actor(cfg, wm, device)
  load_actor_checkpoint(actor, cfg, saved["actor"], for_evaluation=True)
  wm.dynamics.eval().requires_grad_(False)
  actor.eval().requires_grad_(False)
  return wm, actor


class EITPolicyAdapter:
  """Stateful evaluation inputs shared by headless evaluation and viewers.

  ``reset`` consumes the current reset observation, ``act`` is idempotent for
  that frame, and ``advance`` consumes exactly one next observation after a
  physics step. Auto-reset rows receive a new episode and repeated first frame.
  A reference-only scrub refreshes the action while reusing the same posterior.
  Calling ``reset`` never resets the physical environment or visualization.
  """

  def __init__(
    self,
    env,
    actor,
    wm: WorldModel,
    cfg: SuperMimicRunnerCfg,
    *,
    truth_actor=False,
    actor_backend: Callable[[TensorDict], torch.Tensor] | None = None,
    phase_timer: Callable[[str], AbstractContextManager] | None = None,
  ):
    if cfg.estimator_inputs is None or cfg.estimator_inputs.mode != "eval":
      raise ValueError("EIT policy adapter requires estimator_inputs.mode='eval'")
    if wm.dynamics.process_noise_config is None:
      raise ValueError("EIT policy adapter requires stochastic dynamics")
    cfg.validate_estimator_inputs()
    if (
      wm.representation.measurement_config != cfg.estimator_inputs.measurement_noise
      or wm.filter_config != cfg.filter_config
      or wm.initial_prior != cfg.initial_prior
    ):
      raise ValueError("Adapter estimator settings disagree with runner configuration")
    self.env, self.actor, self.wm, self.cfg = env, actor, wm, cfg
    if truth_actor and cfg.estimator_inputs.group != "gt":
      raise ValueError("Truth-input diagnostics require the gt policy")
    self.actor_inputs = (
      replace(cfg.estimator_inputs, mode="train")
      if truth_actor
      else cfg.estimator_inputs
    )
    self.actor_backend = actor_backend if actor_backend is not None else actor
    self.phase_timer = phase_timer
    self.actor.eval()
    self.wm.dynamics.eval()
    self.command = env.unwrapped.command_manager.get_term("motion")
    self.device = next(actor.parameters()).device
    self.num_envs = env.num_envs
    self.provider = BeliefProvider(
      LieBeliefFilter(
        wm.dynamics,
        cfg.estimator_inputs.measurement_noise,
        wm.representation._default_joint_pos,
        config=wm.filter_config,
      ),
      wm.initial_prior,
      differentiable=False,
    )
    self._lower, self._upper = normalized_action_limits(
      env, wm.num_actions, device=self.device
    )
    self.sensors = CollectionObservations(cfg, self.device, torch.initial_seed())
    self._packet = self._gt_noise = self._sensor = None
    self.history: torch.Tensor | None = None
    self.episode_id: torch.Tensor | None = None
    self.time_index: torch.Tensor | None = None
    self.last_inputs: TensorDict | None = None
    self._reset_mask: torch.Tensor | None = None
    self._obs: TensorDict | None = None
    self._actions: torch.Tensor | None = None
    self._reference_key: tuple[torch.Tensor, ...] | None = None

  def _phase(self, name: str):
    """Optional benchmark instrumentation; absent in normal control/evaluation."""
    return nullcontext() if self.phase_timer is None else self.phase_timer(name)

  def _observation(self, obs=None) -> TensorDict:
    if obs is None:
      obs = self.env.get_observations()
    values = {}
    parameter = next(self.actor.parameters())
    for name, width in (("full_state", 71), ("actor", 93)):
      value = obs[name].to(device=self.device)
      if (
        value.shape != (self.num_envs, width)
        or value.dtype != parameter.dtype
        or not torch.isfinite(value).all()
      ):
        raise ValueError(f"Invalid EIT {name} observation")
      values[name] = value.detach().clone()
    if not torch.equal(
      values["actor"][:, 64:], self.env.unwrapped.action_manager.action
    ):
      raise ValueError("Measured previous action differs from executed action")
    return TensorDict(values, batch_size=[self.num_envs])

  @torch.no_grad()
  def reset(self, obs=None) -> None:
    with self._phase("measurement_history"):
      current = self._observation(obs)
      sensor = self.wm.representation.add_proprio_noise(current["actor"])
      self.provider.clear()
      self._sensor, self.history = sensor, None
      self._packet = self._gt_noise = None
      slots = torch.arange(self.num_envs, device=self.device)
      self.episode_id = (
        slots if self.episode_id is None else self.episode_id + self.num_envs
      )
      self.time_index = torch.zeros_like(slots)
      self._reset_mask = torch.ones_like(slots, dtype=torch.bool)
      self._obs, self._actions, self.last_inputs = current, None, None
      self._reference_key = None

  @torch.no_grad()
  def act(self, obs=None) -> torch.Tensor:
    if self._obs is None:
      self.reset(obs)
    elif obs is not None:
      current = self._observation(obs)
      if any(not torch.equal(current[key], self._obs[key]) for key in current.keys()):
        raise ValueError("New observation requires advance() or reset() before act()")
    assert self._obs is not None and self._sensor is not None
    assert self._reset_mask is not None
    with self._phase("filter_and_jacobian"):
      representation = self.wm.representation
      context = self.wm.sim_context.read(self.env.unwrapped)
      full = self._obs["full_state"]
      truth = LieState.from_rep(
        representation.extract_aux_state(full), representation.represent(full)
      )
      if self._packet is None:
        self._packet = self.sensors.packet(
          truth, self._reset_mask, self.time_index, representation.dt
        )
      prepared = self.provider.prepare(
        reuse_committed=True,
        history=self.history
        if self.provider.estimator.dynamics.use_prio_history_for_cov
        else None,
        measurement=self._sensor[:, :64],
        previous_action=self._sensor[:, 64:],
        reset_mask=self._reset_mask,
        context=context,
        episode_id=self.episode_id,
        time_index=self.time_index,
        reset_truth=truth.index,
        collection_packet=self._packet,
      )
      candidate = prepared if isinstance(prepared, PreparedBelief) else None
      belief = (
        prepared.state.belief if isinstance(prepared, PreparedBelief) else prepared
      )
      alignment = self.command.reference_alignment
      reference_key = (
        self.command.time_steps,
        alignment.rotation,
        alignment.translation,
      )
      if (
        self._actions is not None
        and candidate is None
        and self._reference_key is not None
        and all(
          torch.equal(value, previous)
          for value, previous in zip(reference_key, self._reference_key, strict=True)
        )
      ):
        return self._actions.clone()
    # Scrubbing the reference changes goals, not the physical measured frame.
    # Reuse Q for that frame instead of fusing the same measurement a second time.
    with self._phase("features"):
      reference = representation.reference_window(
        self.command.motion,
        self.command.time_steps,
        self.command.reference_alignment,
      )
      posterior = belief.to_actor_input()
      goal, uncertainty = build_actor_features(self.actor_inputs, posterior, reference)
      if not self.actor_inputs.uses_posterior and self._gt_noise is None:
        self._gt_noise = self.sensors.gt_noise(truth.position)
      frame = v8_tracking_frame(
        self._sensor, truth, posterior, reference, self.actor_inputs, self._gt_noise
      )
      if self.history is None:
        history = frame[:, None].repeat(1, self.cfg.history_length, 1)
      else:
        prefix = self.history[:, 1:] if self._actions is None else self.history[:, :-1]
        history = torch.where(
          self._reset_mask[:, None, None],
          frame[:, None],
          torch.cat((prefix, frame[:, None]), 1),
        )
      inputs = build_actor_obs_td(
        {"motion": goal}, history, task_uncertainty=uncertainty
      )
    with self._phase("actor"):
      raw_actions = self.actor_backend(inputs)
    with self._phase("clamp_and_commit"):
      actions = raw_actions.clamp(min=self._lower, max=self._upper)
      if not torch.isfinite(actions).all():
        raise ValueError("EIT actor produced non-finite actions")
      if candidate is not None:
        self.provider.commit(candidate)
      self.history = history
      self.last_inputs = inputs.detach().clone()
      self._actions = actions.detach().clone()
      self._reference_key = tuple(value.clone() for value in reference_key)
      return self._actions.clone()

  @torch.no_grad()
  def advance(self, obs, dones: torch.Tensor) -> None:
    if self._actions is None or self.history is None:
      raise RuntimeError("advance() requires one act() and physical step first")
    with self._phase("measurement_history"):
      current = self._observation(obs)
      if dones.shape != (self.num_envs,) or dones.device != self.device:
        raise ValueError("dones must match the environment batch and device")
      reset = dones.bool()
      sensor = self.wm.representation.add_proprio_noise(current["actor"])
      self._sensor = sensor
      self._packet = self._gt_noise = None
      self.episode_id = self.episode_id + self.num_envs * reset.long()
      self.time_index = torch.where(reset, 0, self.time_index + 1)
      self._reset_mask = reset.clone()
      self._obs, self._actions, self.last_inputs = current, None, None
      self._reference_key = None
