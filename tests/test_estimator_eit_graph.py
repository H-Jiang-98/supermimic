"""Production graph dispatch, accumulation, ownership and rejection boundaries."""

from copy import deepcopy
from dataclasses import replace
from unittest.mock import Mock, patch

import pytest
import torch

from supermimic.estimator import FilterConfig
from supermimic.estimator_inputs import EITInputConfig
from supermimic.imagined_rollout import imagine_step, observe, prepare_rollout
from supermimic.learners.belief_policy_learner import (
  BeliefActorCriticPolicyLearner,
  BeliefPolicyLearnerCfg,
)
from supermimic.learners.two_stage_wm import CovarianceFitCfg, MeanFitCfg
from supermimic.models import ProcessNoiseConfig
from supermimic.runners.eit_training import EITTraining, EITTrainingCfg
from supermimic.runners.supermimic_runner import SuperMimicRunner, SuperMimicRunnerCfg
from supermimic.scripts.check_estimator import stationary_motion
from supermimic.scripts.train_eit import (
  configure_estimator_env_cfg,
  create_env,
  load_env_cfg,
)


@pytest.fixture
def graph_policy(tmp_path):
  if not torch.cuda.is_available():
    pytest.skip("CUDA actor replay regression")
  environments = []

  def make(
    group="belief",
    backend="increment",
    compiled=False,
    return_training=False,
    integrated=False,
    residual_actor=False,
    samples=2,
    history_cov=False,
    policy_version="v9",
    film_hidden_dims=(128, 64),
  ):
    torch.manual_seed(2027)
    motion = tmp_path / "stationary.npz"
    stationary_motion(motion)
    cfg = load_env_cfg("SuperMimic-GenCoord-G1")
    cfg.seed = 2027
    cfg.commands["motion"].motion_file = str(motion)
    cfg.commands["motion"].sampling_mode = "start"
    configure_estimator_env_cfg(cfg)
    env = create_env(cfg, 2, "cuda:0")
    environments.append(env)
    cfg = SuperMimicRunnerCfg.for_estimator_inputs(
      group,
      estimator_inputs=EITInputConfig(
        group=group, residual_actor=residual_actor, policy_version=policy_version
      ),
      process_noise=ProcessNoiseConfig(
        hidden_dims=(8,), use_prio_history_for_cov=history_cov
      ),
      filter_config=FilterConfig(jacobian_backend=backend),
      dynamics_hidden_dims=(16,),
      actor_hidden_dims=(16, 12, 8),
      film_hidden_dims=film_hidden_dims,
      critic_hidden_dims=(16, 12, 8),
      replay_ratio=3 if integrated else 0,
      mean=MeanFitCfg(num_batches=1, batch_size=2, window_frames=3),
      cov=CovarianceFitCfg(batch_size=4, pair_budget=4, validation_pairs=4),
      buffer_size=8,
      sampling_mode="start",
      heading_dropout_probability=0 if policy_version == "v8" else 0.25,
      heading_rate_hz=(5.0, 5.0) if policy_version == "v8" else (0.5, 5.0),
    )
    cfg.policy.batch_size = 2
    runner = SuperMimicRunner(
      env, cfg, "SuperMimic-GenCoord-G1", device="cuda:0", compile_eit=compiled
    )
    training = EITTraining(
      runner,
      EITTrainingCfg(
        validation_stride=2,
        validation_batch_size=2,
        posterior_save_stride=1,
        **(
          dict(
            lambda_nll=1.0,
            cov_num_windows=4,
            cov_horizon=2,
            cov_validation_horizon=2,
            cov_validation_windows=2,
          )
          if history_cov
          else {}
        ),
      ),
      policy_cfg=BeliefPolicyLearnerCfg(
        batch_size=2,
        num_samples=samples,
        microbatch_size=2,
        horizon=2,
        critic_epochs=1,
        critic_minibatches=2,
      ),
      policy_cuda_graphs=True,
    )
    training.run_step()
    policy = training.policy
    starts = runner.wm_env.prepare_policy_starts(
      torch.arange(2, device="cuda:0"),
      torch.zeros(2, device="cuda:0", dtype=torch.long),
    )
    return (training if return_training else policy), starts

  yield make
  for env in environments:
    env.close()


def reference_for(policy, compiled=False):
  reference = BeliefActorCriticPolicyLearner(
    deepcopy(policy.actor),
    deepcopy(policy.critic),
    policy.wm_env,
    policy.cfg,
    compile_kernels=compiled,
  )
  reference.load_state_dict(policy.state_dict())
  return reference


def assert_policy_close(actual, expected, *, check_gradients=True):
  assert_tree_close(
    (actual.actor.state_dict(), actual.critic.state_dict(), actual.state_dict()),
    (expected.actor.state_dict(), expected.critic.state_dict(), expected.state_dict()),
    atol=2e-5,
    rtol=1e-3,
  )
  if check_gradients:
    torch.testing.assert_close(
      [p.grad for p in actual.actor.parameters()],
      [p.grad for p in expected.actor.parameters()],
      atol=2e-5,
      rtol=1e-3,
    )


def assert_tree_close(actual, expected, *, atol, rtol, equal_nan=False):
  left, left_spec = torch.utils._pytree.tree_flatten_with_path(actual)
  right, right_spec = torch.utils._pytree.tree_flatten(expected)
  assert left_spec == right_spec
  for (path, a), b in zip(left, right, strict=True):
    if isinstance(a, torch.Tensor):
      torch.testing.assert_close(
        a,
        b,
        atol=atol,
        rtol=rtol,
        equal_nan=equal_nan,
        msg=lambda msg, path=path: f"{path}: {msg}",
      )
    else:
      assert a == b


@pytest.mark.parametrize("group", ["mean", "belief"])
@pytest.mark.parametrize("backend", ["vmap", "increment"])
def test_graph_updates_match_eager_and_stop_python_rollout(
  graph_policy, group, backend
):
  policy, starts = graph_policy(group, backend)
  reference = reference_for(policy)
  policy._rollout_kernel = Mock(wraps=policy._rollout_kernel)
  model_before = deepcopy(policy.wm_env.dynamics.state_dict())
  provider = policy.wm_env.posterior_provider
  provider_before = provider.state, provider.generation
  policy._policy_update = Mock(wraps=policy._policy_update)
  optimizer_calls = []
  for optimizer in (*policy.actor_optimizers, *policy.critic_optimizers):
    optimizer.step = Mock(wraps=optimizer.step)
    optimizer_calls.append(optimizer.step)
  previous_metrics = None
  for step in range(6):
    # Valid changing inputs must be copied into fixed graph storage.
    starts.batch["sensor_window"][:, :, 0].add_(0.001)
    noises = policy.draw_noises(starts)
    torch.testing.assert_close(noises, reference.draw_noises(starts))
    actual = policy.update_from(starts, *noises)
    expected = reference.update_from(starts, *noises)
    torch.testing.assert_close(actual, expected, atol=2e-5, rtol=1e-3, equal_nan=True)
    assert_policy_close(policy, reference)
    if previous_metrics is not None:
      torch.testing.assert_close(
        previous_metrics[0], previous_metrics[1], equal_nan=True
      )
    previous_metrics = actual, deepcopy(actual)
    if step == 3:
      assert policy._policy_graph.captures == 1
      addresses = [
        p.grad.data_ptr() for p in policy.actor.parameters() if p.grad is not None
      ]
    if step > 3:
      assert addresses == [
        p.grad.data_ptr() for p in policy.actor.parameters() if p.grad is not None
      ]
    # These live buffers can change between updates without recapture.
    with torch.no_grad():
      for learner in (policy, reference):
        learner.actor.obs_normalizer._mean.add_(0.0001)
        next(learner.critic.parameters()).add_(0.00001)
  assert policy._policy_update.call_count == 4  # Three whole updates plus capture.
  assert policy._rollout_kernel.call_count == 8  # Two microbatches per Python call.
  assert [call.call_count for call in optimizer_calls] == [4, 4, 8, 8]
  assert policy._policy_graph.replay_calls == 3
  assert policy.actor_steps == 6 and policy.critic_steps == 12
  torch.testing.assert_close(policy.wm_env.dynamics.state_dict(), model_before)
  assert (
    provider.state is provider_before[0] and provider.generation == provider_before[1]
  )


@pytest.mark.filterwarnings("error:The AccumulateGrad node")
def test_compiled_graph_restore_and_tail_fallback(graph_policy):
  policy, starts = graph_policy(compiled=True)
  reference = reference_for(policy, compiled=True)
  for _ in range(4):
    noises = policy.draw_noises(starts)
    reference.draw_noises(starts)
    policy.update_from(starts, *noises)
    reference.update_from(starts, *noises)
  assert_policy_close(policy, reference)
  saved = policy.state_dict()
  captured = policy._policy_graph
  broken = deepcopy(saved)
  broken["actor_steps"] = -1
  with pytest.raises(ValueError):
    policy.load_state_dict(broken)
  assert policy._policy_graph is captured
  del captured  # Do not keep the old graph/AccumulateGrad alive across restoration.
  policy.load_state_dict(saved)
  assert policy._policy_graph is None
  for _ in range(4):
    noises = policy.draw_noises(starts)
    reference.draw_noises(starts)
    policy.update_from(starts, *noises)
    reference.update_from(starts, *noises)
  assert_policy_close(policy, reference)
  assert policy._policy_graph.captures == 1
  # Expanded N=4 has a tail for M=3: release the graph and use the original path.
  policy.cfg = reference.cfg = replace(policy.cfg, microbatch_size=3)
  noises = policy.draw_noises(starts)
  reference.draw_noises(starts)
  policy.update_from(starts, *noises)
  reference.update_from(starts, *noises)
  assert policy.graph_status["reason"] == "tail_microbatch"
  assert policy._policy_graph is None
  assert_policy_close(policy, reference)

  policy.cfg = replace(policy.cfg, microbatch_size=2)
  # Isolate re-entry from accumulated float32 drift in the preceding nine updates.
  reference = reference_for(policy, compiled=True)
  for _ in range(4):
    noises = policy.draw_noises(starts)
    reference.draw_noises(starts)
    policy.update_from(starts, *noises)
    reference.update_from(starts, *noises)
  assert policy._policy_graph.captures == 1
  assert_policy_close(policy, reference)


@pytest.mark.parametrize(
  "failure",
  [
    "rollout",
    "gradient",
    "critic_gradient",
    "overflow",
    "storage",
    "optimizer_storage",
    "stale",
    "noise",
  ],
)
def test_replay_failure_boundaries_and_cache_cleanup(graph_policy, failure):
  policy, starts = graph_policy()
  gate = torch.ones((), device="cuda:0")
  module = policy.critic if failure == "critic_gradient" else policy.actor
  handle = next(module.parameters()).register_hook(
    (lambda gradient: torch.where(gate > 1, torch.full_like(gradient, 1e20), gradient))
    if failure == "overflow"
    else (lambda gradient: gradient * gate)
  )
  for _ in range(4):
    policy.update_from(starts, *policy.draw_noises(starts))
  assert policy._policy_graph.captures == 1
  if failure == "rollout":
    with torch.no_grad():
      policy.actor.decoder[-1].bias.fill_(float("inf"))
  elif failure in ("gradient", "critic_gradient"):
    gate.fill_(float("inf"))
  elif failure == "overflow":
    gate.fill_(2)
  elif failure == "storage":
    policy.actor.obs_normalizer._mean = policy.actor.obs_normalizer._mean.clone()
  elif failure == "optimizer_storage":
    state = next(iter(policy.actor_optimizers[0].state.values()))
    state["exp_avg"] = state["exp_avg"].clone()
  elif failure == "stale":
    starts = replace(starts, insert_count=starts.insert_count - 1)
  noises = policy.draw_noises(starts)
  if failure == "noise":
    noises[1].fill_(float("nan"))
  before = deepcopy(
    (policy.actor.state_dict(), policy.critic.state_dict(), policy.state_dict())
  )
  with pytest.raises((FloatingPointError, RuntimeError, ValueError)):
    policy.update_from(starts, *noises)
  after = policy.actor.state_dict(), policy.critic.state_dict(), policy.state_dict()
  # Drawing caller-owned noises is allowed to advance only their RNG streams.
  before[-1]["rng"] = after[-1]["rng"]
  if failure in ("rollout", "gradient", "critic_gradient", "overflow"):
    assert after[-1]["actor_steps"] == before[-1]["actor_steps"] + 1
    assert after[-1]["critic_steps"] == before[-1]["critic_steps"] + 2
    adam = after[-1]["actor_optimizers"][0]["state"]
    assert all(float(state["step"]) == policy.actor_steps for state in adam.values())
  else:
    assert_tree_close(after, before, atol=0, rtol=0, equal_nan=True)
  assert policy._policy_graph is None
  assert all(p.grad is None for p in policy.actor.parameters())
  handle.remove()


def test_cpu_request_keeps_existing_update_path():
  from tests.test_estimator_belief_policy import setup

  policy, starts, noises = setup()
  policy.cuda_graphs = True
  policy.update_from(starts, *noises)
  assert policy.graph_status == {
    "requested": True,
    "reason": "cpu",
    "scope": "actor_critic",
  }


def test_collection_and_normalization_between_updates_reuse_graph(graph_policy):
  training, starts = graph_policy(return_training=True)
  policy = training.policy
  for _ in range(4):
    policy.update_from(starts, *policy.draw_noises(starts))
  captured = policy._policy_graph
  count = policy.actor.obs_normalizer.count.clone()
  training.run_step()
  assert policy.actor.obs_normalizer.count > count
  model = policy.wm_env.dynamics
  model.begin_write()
  with torch.no_grad():
    next(model.parameters()).add_(0.0001)
  model.finish_write()
  fresh = policy.wm_env.prepare_policy_starts(
    torch.arange(2, device="cuda:0"), torch.zeros(2, device="cuda:0", dtype=torch.long)
  )
  reference = reference_for(policy)
  noises = policy.draw_noises(fresh)
  reference.draw_noises(fresh)
  policy.update_from(fresh, *noises)
  reference.update_from(fresh, *noises)
  assert_policy_close(policy, reference)
  assert policy._policy_graph is captured and captured.captures == 1


@pytest.mark.parametrize(
  "samples,microbatch,critic_microbatch,minibatches",
  [(1, 2, None, 4), (2, 2, 3, 2), (1, 2, 1, 20)],
)
def test_single_graph_batch_layouts(
  graph_policy, samples, microbatch, critic_microbatch, minibatches
):
  policy, starts = graph_policy()
  policy.cfg = replace(
    policy.cfg,
    num_samples=samples,
    microbatch_size=microbatch,
    critic_microbatch_size=critic_microbatch,
    critic_minibatches=minibatches,
    critic_epochs=2,
  )
  reference = reference_for(policy)
  process_rng = policy.generators["process"].get_state().clone()
  for _ in range(5):
    noise = policy.draw_noises(starts)
    torch.testing.assert_close(noise, reference.draw_noises(starts))
    actual = policy.update_from(starts, *noise)
    expected = reference.update_from(starts, *noise)
    torch.testing.assert_close(actual, expected, atol=2e-5, rtol=1e-3, equal_nan=True)
    assert_policy_close(policy, reference)
  assert policy._policy_graph.captures == 1 and policy._policy_graph.replay_calls == 2
  if samples == 1:
    assert torch.equal(policy.generators["process"].get_state(), process_rng)


def test_optimizer_learning_rates_are_live_or_recaptured(graph_policy):
  policy, starts = graph_policy()
  reference = reference_for(policy)

  def update_both():
    noise = policy.draw_noises(starts)
    reference.draw_noises(starts)
    policy.update_from(starts, *noise)
    reference.update_from(starts, *noise)
    assert_policy_close(policy, reference)

  for _ in range(4):
    update_both()
  captured_id = id(policy._policy_graph)
  for learner in (policy, reference):
    learner.actor_optimizers[0].param_groups[0]["lr"].mul_(0.8)
  update_both()
  assert id(policy._policy_graph) == captured_id
  for learner in (policy, reference):
    learner.actor_optimizers[1].param_groups[0]["lr"] *= 0.8
  update_both()
  assert policy._policy_graph.warmup_calls == 1
  assert policy._policy_graph.captures == 0
  for _ in range(3):
    update_both()
  assert policy._policy_graph.captures == 1


@pytest.mark.filterwarnings("error:The AccumulateGrad node")
@pytest.mark.parametrize(
  "policy_version,group,history_cov",
  [
    ("v9", "belief", True),
    ("v9", "belief", False),
    ("v8", "gt", False),
    ("v8", "mean", False),
    ("v8", "belief", False),
  ],
)
def test_online_model_policy_graph_save_and_resume(
  graph_policy, tmp_path, policy_version, group, history_cov
):
  training, _ = graph_policy(
    group,
    history_cov=history_cov,
    return_training=True,
    integrated=True,
    policy_version=policy_version,
    compiled=history_cov or policy_version == "v8",
    residual_actor=policy_version == "v8",
    samples=1 if policy_version == "v8" else 2,
  )
  model_before = deepcopy(training.runner._dynamics.state_dict())
  estimator = training.runner.posterior_provider.estimator
  with patch.object(
    estimator, "correct_heading", wraps=estimator.correct_heading
  ) as heading:
    for _ in range(11):
      training.run_step()
  if policy_version == "v8":
    assert heading.call_count > 0
  policy = training.policy
  assert training.learner.mean_steps > 0 and training.learner.cov_steps > 0
  assert policy.actor_steps >= 4 and policy._policy_graph.captures == 1
  assert any(
    not torch.equal(value, model_before[name])
    for name, value in training.runner._dynamics.state_dict().items()
  )
  assert (
    training.last_profile["runtime"]["policy_cuda_graph"]["scope"] == "actor_critic"
  )
  assert policy.last_profile.keys() == {
    "policy_prepare_seconds",
    "policy_update_seconds",
    "policy_check_seconds",
  }
  path = tmp_path / "training.pt"
  training.save(path)
  saved = torch.load(path, weights_only=True, map_location="cuda:0")
  before = policy.actor_steps
  training.load_state_dict(saved)
  assert policy._policy_graph is None
  for _ in range(8):
    training.run_step()
  assert policy.actor_steps >= before + 4
  assert policy._policy_graph.captures == 1
  assert policy._policy_graph.replay_calls > 1


def test_baseline_replay_posterior_independence(graph_policy):
  policy, starts = graph_policy("gt")
  env = policy.wm_env
  # Disallow access to the entire imagined filter, including graph eligibility
  # and capture-state checks. Real collection already ran with its own filter.
  env.posterior_provider = None
  policy.cuda_graphs = False
  noises = policy.draw_noises(starts)

  def trace():
    batch = env.prepare_policy_starts(
      starts.batch["episode_id"], starts.batch["time_index"]
    )
    assert batch.belief is None
    actions = []
    decode = policy._decode

    def record(*args):
      outputs = decode(*args)
      actions.append(outputs[0].detach())
      return outputs

    with patch.object(policy, "_decode", record):
      result = policy._rollout_result(
        batch.repeat_interleave(policy.cfg.num_samples),
        *(noise.flatten(1, 2) for noise in noises[:2]),
        policy.cfg.horizon,
        noises[2].flatten(1, 2),
      )
    assert not result.invalid.any()
    gradients = torch.autograd.grad(
      result.returns.sum(),
      tuple(
        p
        for opt in policy.actor_optimizers
        for group in opt.param_groups
        for p in group["params"]
      ),
    )
    assert any(value.any() for value in gradients)
    return actions, result.returns.detach(), gradients

  ref = trace()
  cache = env.replay_buffer.posterior_cache.storage
  cache["posterior_mean"].fill_(float("nan"))
  cache["posterior_sqrt_tril"].fill_(float("nan"))
  actual = trace()
  torch.testing.assert_close(actual[:2], ref[:2], rtol=0, atol=0)
  # The encoder gradient accumulates into repeated motion frames on CUDA.
  torch.testing.assert_close(actual[2], ref[2], rtol=1e-5, atol=1e-7)
  policy.update_from(starts, *noises)
  assert policy.actor_steps == 1


def test_baseline_prepared_reset_and_step_match_tensor_rollout(graph_policy):
  policy, starts = graph_policy("gt")
  env = policy.wm_env
  process, measurement, gt_noise = (n[:, :, 0] for n in policy.draw_noises(starts))
  prepared = prepare_rollout(env, starts, 2, process, measurement, gt_noise)
  provider = env.posterior_provider
  generation = provider.generation
  for attached in (True, False):
    env.posterior_provider = provider if attached else None
    obs = env.reset_prepared(starts)
    state = prepared.state
    for t in range(3):
      expected, _ = observe(env, prepared, state, t)
      for key in expected.keys():
        torch.testing.assert_close(obs[key], expected[key])
      if t < 2:
        action = policy.actor(obs)
        noise = None if t == 0 else process[t]
        state, reward, done, _ = imagine_step(
          env, prepared, state, action, noise, measurement[t], t
        )
        with (
          patch("torch.randn_like", return_value=gt_noise[t]),
          torch.profiler.profile(
            activities=[torch.profiler.ProfilerActivity.CPU]
          ) as prof,
        ):
          obs, actual_reward, actual_done, _ = env.step(
            action, process_noise=noise, measurement_noise=measurement[t]
          )
        ops = {event.key for event in prof.key_averages()}
        assert not {"aten::item", "aten::_local_scalar_dense", "aten::equal"} & ops
        torch.testing.assert_close(actual_reward, reward)
        torch.testing.assert_close(actual_done, done)
    assert provider.generation == generation


@pytest.mark.parametrize("residual,samples", [(True, 1), (False, 2)])
def test_compiled_baseline_graph_matches_eager(graph_policy, residual, samples):
  policy, starts = graph_policy(
    "gt", compiled=True, residual_actor=residual, samples=samples
  )
  policy.wm_env.posterior_provider = None
  reference = reference_for(policy, compiled=True)
  for _ in range(5):
    noises = policy.draw_noises(starts)
    reference.draw_noises(starts)
    actual = policy.update_from(starts, *noises)
    expected = reference.update_from(starts, *noises)
    torch.testing.assert_close(actual, expected, atol=2e-5, rtol=1e-3, equal_nan=True)
    assert_policy_close(policy, reference)
  assert policy.graph_status["captures"] == 1
  assert policy.graph_status["replay_calls"] == 2


@pytest.mark.parametrize(
  "group,compiled,film_hidden_dims,jacobian_grad",
  [
    (group, compiled, (128, 64), True)
    for compiled in (False, True)
    for group in ("gt", "mean", "belief")
  ]
  + [
    pytest.param("belief", True, (24, 12, 8), True, id="custom-film"),
    pytest.param("belief", True, (128, 64), False, id="frozen-transition-jacobian"),
  ],
)
def test_v8_complete_graph_update_matches_uncaptured(
  graph_policy, group, compiled, film_hidden_dims, jacobian_grad
):
  policy, starts = graph_policy(
    group, compiled=compiled, policy_version="v8", film_hidden_dims=film_hidden_dims
  )
  policy.cfg = replace(policy.cfg, policy_transition_jacobian_grad=jacobian_grad)
  if group == "belief":
    # Exercise a live covariance-to-action path. At zero FiLM initialization,
    # tiny first hidden-layer gradients make Muon's normalization amplify FP32
    # roundoff; the online save/resume test separately covers that initialization.
    with torch.no_grad():
      policy.actor.film[-1].weight.normal_(std=0.01)
  # Isolate capture/replay from compiler fusion. Fixed-input eager/compiled
  # returns, states and gradients are compared separately in test_estimator_v8_cuda.
  reference = reference_for(policy, compiled=compiled)
  policy._rollout_kernel = Mock(wraps=policy._rollout_kernel)
  for _ in range(6):
    noise = policy.draw_noises(starts)
    torch.testing.assert_close(noise, reference.draw_noises(starts))
    a = policy.update_from(starts, *noise)
    b = reference.update_from(starts, *noise)
    torch.testing.assert_close(a, b, atol=2e-5, rtol=1e-3, equal_nan=True)
    assert_policy_close(policy, reference)
    starts.batch["sensor_window"][:, :, 93:].add_(0.001)
  assert policy._policy_graph.captures == 1
  assert policy._policy_graph.replay_calls == 3
  assert policy._rollout_kernel.call_count == 8
