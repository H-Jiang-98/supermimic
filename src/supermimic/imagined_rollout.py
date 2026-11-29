"""Prepared, functional imagination: no provider transactions or environment writes.

Preparation is an eager boundary. ``observe`` and ``imagine_step`` consume only
local tensors and read-only model/configuration dependencies. Their device-side
status is checked by the caller: before eager optimization, or after the complete
actor/critic update when CUDA graph replay is enabled.
"""

from dataclasses import dataclass

import torch

from supermimic.belief import BeliefState
from supermimic.critic_inputs import (
  build_critic_features_kernel,
  critic_feature_constants,
)
from supermimic.estimator import LieBeliefFilter
from supermimic.estimator_inputs import (
  EpisodeAlignment,
  ReferenceWindow,
  build_actor_critic_goals_kernel,
  covariance_encoding_constants,
  v8_tracking_frame,
  validate_reference_batch,
)
from supermimic.tasks.task_spec import build_actor_obs_td
from supermimic.utils.lie_state import LieState
from supermimic.utils.validation import rotation_valid


@dataclass(frozen=True)
class ImaginedState:
  belief: BeliefState | None
  aux: torch.Tensor
  rep: torch.Tensor
  history: torch.Tensor
  last_action: torch.Tensor
  motion_time: torch.Tensor


@dataclass(frozen=True)
class PreparedRollout:
  state: ImaginedState
  estimator: LieBeliefFilter | None
  context: torch.Tensor
  reference: ReferenceWindow  # Flattened time-major reference batch.
  bodies: tuple[torch.Tensor, ...]  # One (H+1, B, ...) tensor per body channel.
  motion_times: torch.Tensor
  measurement_std: torch.Tensor
  actor_encoding: tuple | None
  critic_encoding: tuple | None
  critic_group: str
  gt_noise: torch.Tensor | None = None

  def reference_at(self, step):
    batch = self.context.shape[0]
    return self.reference.index(slice(step * batch, (step + 1) * batch))

  def bodies_at(self, step):
    return tuple(value[step] for value in self.bodies)


@dataclass(frozen=True)
class RolloutResult:
  returns: torch.Tensor
  critic_data: tuple[torch.Tensor, torch.Tensor]
  metrics: dict[str, torch.Tensor]
  auxiliary_loss: torch.Tensor | float
  final_state: ImaginedState | None
  invalid: torch.Tensor
  reward_return: torch.Tensor
  bootstrap: torch.Tensor

  def legacy_tuple(self, return_components=False):
    values = (self.returns, self.critic_data, self.metrics)
    if return_components:
      return (*values, (self.reward_return, self.bootstrap))
    return values


@torch.inference_mode(False)
@torch.no_grad()
def prepare_rollout(
  env, start, horizon, process_noise, measurement_noise, gt_noise=None
):
  """Validate/copy detached initial conditions; precompute clip-clamped references."""
  batch, belief = env.validate_policy_start(start)
  if type(horizon) is not int or horizon < 1:
    raise ValueError("Rollout horizon must be positive")
  for name, noise, width in (
    ("process", process_noise, 70),
    ("measurement", measurement_noise, 64),
  ):
    if (
      noise.shape != (horizon, len(start), width)
      or noise.device != batch["state"].device
      or noise.dtype != batch["state"].dtype
      or not torch.isfinite(noise).all()
    ):
      raise ValueError(f"Invalid rollout {name} noise")
  if env.estimator_input_config.v8 and env.estimator_input_config.group == "gt":
    if (
      gt_noise is None
      or gt_noise.shape != (horizon, len(start), 9)
      or gt_noise.dtype != batch["state"].dtype
      or gt_noise.device != batch["state"].device
      or not torch.isfinite(gt_noise).all()
    ):
      raise ValueError("Invalid rollout GT noise")
  return prepare_validated_rollout(env, batch, belief, horizon, gt_noise)


@torch.inference_mode(False)
@torch.no_grad()
def prepare_validated_rollout(env, batch, belief, horizon, gt_noise=None):
  """Build the references and initial state for a slice of validated rollout inputs."""
  aux, rep = env._unpack_initial_states(batch)
  times = batch["motion_time"]
  ends = env.motion.motion_ends
  if (
    ends.ndim != 1
    or not ends.numel()
    or ends.dtype != torch.long
    or ends.device != times.device
    or (ends <= 0).any()
    or (ends[1:] <= ends[:-1]).any()
  ):
    raise ValueError("Invalid reference clip ends")
  last = ends[torch.searchsorted(ends, times, right=True)] - 1
  grid = torch.minimum(
    times + torch.arange(horizon + 1, device=times.device)[:, None], last
  )
  frames = grid.flatten()
  alignment = EpisodeAlignment(
    batch["alignment_rotation"].repeat(horizon + 1, 1, 1),
    batch["alignment_translation"].repeat(horizon + 1, 1),
  )
  windows = env.representation.reference_window(env.motion, frames, alignment)
  body = env._aligned_reference_bodies(env.motion.body_state(frames), alignment)
  validate_reference_batch(windows, batch_size=frames.numel(), like=rep, bodies=body)
  config = env.estimator_input_config
  local = config.local_control
  critic_config = env._eit_critic_config()
  if critic_config.group != config.group:
    raise ValueError("Critic group and input configuration disagree")
  std = config.measurement_noise.standard_deviations(
    29, device=rep.device, dtype=rep.dtype
  )
  return PreparedRollout(
    ImaginedState(
      belief, aux, rep, batch["sensor_window"], batch["prev_action"], times
    ),
    None if config.unfiltered_policy else env.posterior_provider.estimator,
    batch["sim_ctx"],
    windows,
    tuple(value.unflatten(0, grid.shape) for value in body),
    grid,
    std,
    covariance_encoding_constants(
      rep, config.covariance_scales, config.covariance_std_floor
    )
    if config.uses_uncertainty and (not local or config.v8)
    else None,
    critic_feature_constants(rep, critic_config)
    if critic_config.group != "A" and (not local or config.v8)
    else None,
    critic_config.group,
    gt_noise,
  )


@torch.no_grad()
def rows_invalid(*values):
  invalid = torch.zeros(values[0].shape[0], dtype=torch.bool, device=values[0].device)
  for value in values:
    invalid = invalid | ~torch.isfinite(value.reshape(value.shape[0], -1)).all(-1)
  return invalid


def observe(env, prepared, state, step):
  full = LieState.from_rep(state.aux, state.rep)
  truth = (
    full
    if env.estimator_input_config.local_control
    else env.representation.true_rpv(state.aux, state.rep)
  )
  actor, uncertainty, goal, invalid = build_actor_critic_goals_kernel(
    env.estimator_input_config,
    truth,
    state.belief.to_actor_input() if state.belief is not None else None,
    prepared.reference_at(step),
    prepared.actor_encoding,
    prepared.context,
  )
  critic = build_critic_features_kernel(
    full,
    goal,
    state.history,
    prepared.context,
    state.belief,
    group=prepared.critic_group,
    constants=prepared.critic_encoding,
    actor_condition=uncertainty,
    policy_version=env.estimator_input_config.policy_version,
  )
  obs = build_actor_obs_td(
    {"motion": actor}, state.history, critic=critic, task_uncertainty=uncertainty
  )
  invalid = invalid | rows_invalid(*obs.values()) | ~rotation_valid(truth.rotation)
  return obs, invalid


def imagine_step(
  env,
  prepared,
  state,
  actions,
  process_noise,
  measurement_noise,
  step,
  *,
  transition_jacobian_grad=True,
):
  """Advance one rollout frame using the chosen outer gradient through F."""
  executed = env.limit_actions(actions)
  aux, rep, joints, done, reward = env._wm_step_kernel(
    state.rep,
    state.aux,
    executed,
    state.last_action,
    prepared.context,
    prepared.bodies_at(step),
    process_noise=process_noise,
  )
  sensor = env.representation.compute_actor_sensor(
    rep,
    prepared.context,
    aux_state=aux,
    joint_state=joints,
    last_action=executed,
    noisy=False,
  )
  sensor = torch.cat(
    (sensor[..., :64] + measurement_noise * prepared.measurement_std, sensor[..., 64:]),
    -1,
  )
  invalid = rows_invalid(actions, aux, rep, joints, done, reward, sensor)
  belief = None
  if not env.estimator_input_config.unfiltered_policy:
    mean, lower, filter_invalid = prepared.estimator.predict_correct_kernel(
      state.belief.mean,
      state.belief.covariance_sqrt,
      executed,
      prepared.context,
      sensor[..., :64],
      measurement_std=prepared.measurement_std,
      transition_jacobian_grad=transition_jacobian_grad,
    )
    belief = BeliefState(mean, covariance_sqrt=lower)
    invalid = invalid | filter_invalid
  if env.estimator_input_config.v8:
    sensor = v8_tracking_frame(
      sensor,
      LieState.from_rep(aux, rep),
      belief.to_actor_input() if belief is not None else None,
      prepared.reference_at(step + 1),
      env.estimator_input_config,
      prepared.gt_noise[step] if prepared.gt_noise is not None else None,
    )
  history = torch.cat((state.history[:, 1:], sensor.unsqueeze(1)), dim=1)
  next_state = ImaginedState(
    belief,
    aux,
    rep,
    history,
    executed,
    prepared.motion_times[step + 1],
  )
  return next_state, reward, done, invalid
