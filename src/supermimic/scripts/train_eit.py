"""Train full estimator-in-the-loop actor, critic and stochastic world model."""

from __future__ import annotations

import argparse
import os
from dataclasses import asdict
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import cast

import mjlab.tasks  # noqa: F401
import torch
from mjlab.tasks.registry import load_env_cfg

import supermimic.tasks  # noqa: F401
from supermimic.belief import GaussianStatePrior
from supermimic.critic_inputs import CRITIC_INPUT_VERSION
from supermimic.eit_methods import METHODS, POLICY_VERSIONS
from supermimic.estimator import FilterConfig
from supermimic.estimator_inputs import EITInputConfig
from supermimic.learners.belief_policy_learner import BeliefPolicyLearnerCfg
from supermimic.measurement_frequency import noise_range
from supermimic.models import ProcessNoiseConfig
from supermimic.motion_command import MotionCommandCfg
from supermimic.reward_config import REWARD_WEIGHTS, TrackingRewardCfg
from supermimic.runners.eit_training import (
  EITTraining,
  EITTrainingCfg,
  initialization_fingerprint,
  saved_loop_config,
)
from supermimic.runners.run_config import (
  EIT_INITIALIZATION_VERSION,
  INITIALIZATION_VERSIONS,
  load_runner_cfg,
)
from supermimic.runners.supermimic_runner import SuperMimicRunner, SuperMimicRunnerCfg
from supermimic.scripts.train_utils import (
  add_model_fit_args,
  create_env,
  model_fit_configs,
)
from supermimic.tasks.env_cfgs import (
  configure_estimator_env_cfg,
  configure_tracking_reward,
)


def _preparation_fingerprint(bundle: dict) -> str:
  # Keep the published artifact digest intact for checkpoints. Only the
  # compatibility check ignores the method that produced the common weights.
  content = {key: value for key, value in bundle.items() if key != "generation_group"}
  return initialization_fingerprint(content, include_model_revision=False)


def _reference_path(reference: Path, output: Path, *inputs: Path | None) -> Path:
  path = reference.resolve()
  snapshots = (output / "snapshots").resolve()
  reserved = (
    "training.pt",
    "world_model.pt",
    "actor.pt",
    "critic.pt",
    "metrics.jsonl",
    "profiling.jsonl",
    "profiling_recovery.json",
    "wandb_run.json",
    ".belief-training.lock",
    ".eit-log-interval.json",
  )
  protected = {item.resolve() for item in inputs if item is not None}
  protected.update((output / name).resolve() for name in reserved)
  if (
    path in protected
    or path.is_relative_to(snapshots)
    or any(
      path.is_relative_to((output / name).resolve())
      for name in (
        "wandb",
        "wandb-data",
        "wandb-cache",
        ".eit-publication",
        ".eit-initializing",
      )
    )
  ):
    raise ValueError(
      "--resume-reference must be separate from training inputs, logs and snapshots"
    )
  return path


def main():
  parser = argparse.ArgumentParser(
    description=__doc__,
    allow_abbrev=False,
    formatter_class=argparse.ArgumentDefaultsHelpFormatter,
  )
  parser.add_argument("--reward-version", choices=("v1", "v2"))
  for name in REWARD_WEIGHTS:
    parser.add_argument(
      "--reward-" + name.replace("_", "-"), type=float, dest="reward_" + name
    )
  parser.add_argument("--motion-file", required=True)
  parser.add_argument("--env.sim.mujoco.iterations", dest="iterations", type=int)
  parser.add_argument("--env.sim.mujoco.ls-iterations", dest="ls_iterations", type=int)
  parser.add_argument("--output", type=Path)
  parser.add_argument(
    "--prepare-initialization",
    action="store_true",
    help="Publish the shared initialization at --initialization and exit before training",
  )
  parser.add_argument("--resume", type=Path)
  parser.add_argument(
    "--resume-reference",
    type=Path,
    help="Publish live next-update evidence before committing the final checkpoint",
  )
  parser.add_argument(
    "--initialization",
    type=Path,
    help=(
      "Shared tracking policy initial weights (default: output parent/"
      f"{EIT_INITIALIZATION_VERSION}_{CRITIC_INPUT_VERSION}_"
      "noise<fingerprint>_seed<seed>.pt)"
    ),
  )
  parser.add_argument("--group", choices=METHODS)
  parser.add_argument("--policy-version", choices=POLICY_VERSIONS)
  parser.add_argument("--gt-rotation-std", type=float, default=0.03)
  parser.add_argument("--gt-position-std", type=float, default=0.03)
  parser.add_argument("--gt-velocity-std", type=float, default=0.20)
  parser.add_argument("--heading-dropout-probability", type=float)
  parser.add_argument("--heading-min-hz", type=float)
  parser.add_argument("--heading-max-hz", type=float)
  parser.add_argument("--xy-std", type=float, nargs="+")
  parser.add_argument("--heading-std", type=float, nargs="+")
  parser.add_argument("--residual-actor", action="store_true")
  parser.add_argument("--stepwise-motion-encoder", action="store_true")
  for name in GaussianStatePrior.names:
    parser.add_argument(
      "--prior-" + name.replace("_", "-"),
      type=float,
      nargs="+" if name in ("attitude", "position") else None,
      help="One shared std or three local axis stds"
      if name in ("attitude", "position")
      else "Initial belief standard deviation",
    )
  parser.add_argument(
    "--device", default="cuda:0" if torch.cuda.is_available() else "cpu"
  )
  parser.add_argument(
    "--eager", action="store_true", help="Disable CUDA training kernel compilation"
  )
  parser.add_argument("--seed", type=int, default=2026)
  parser.add_argument(
    "--num-envs", type=int, default=1024, help="Parallel physical environments"
  )
  parser.add_argument(
    "--max-episode-steps",
    type=int,
    default=EITTrainingCfg.max_episode_steps,
    help="Maximum control steps per physical episode. Resume uses the saved limit.",
  )
  parser.add_argument(
    "--max-iterations",
    type=int,
    default=1_000_000,
    help="Cumulative physical steps per environment, including before resume",
  )
  parser.add_argument("--replay-ratio", type=float, default=16)
  parser.add_argument(
    "--save-interval",
    type=int,
    help="Physical collection steps between saves (runner default: 1000)",
  )
  parser.add_argument(
    "--log-interval",
    type=int,
    help="Physical collection steps between logs (runner default: 10)",
  )
  parser.add_argument(
    "--sampling-mode", choices=("return", "uniform"), default="return"
  )
  parser.add_argument(
    "--buffer-size", type=int, default=1000, help="Retained frames per environment"
  )
  parser.add_argument(
    "--posterior-save-stride",
    type=int,
    default=1,
    help="Save Q[t|t] every S collection steps; resume uses saved stride",
  )
  parser.add_argument(
    "--use-prio-history-for-cov", action=argparse.BooleanOptionalAction, default=None
  )
  parser.add_argument(
    "--store-compact-cov",
    action=argparse.BooleanOptionalAction,
    default=EITTrainingCfg.store_compact_cov,
    help="Cache only the RPV posterior and reconstruct other coordinates from the sampled observation",
  )
  add_model_fit_args(parser)
  validation = parser.add_argument_group("world model online validation")
  validation.add_argument(
    "--validation-stride",
    type=int,
    default=EITTrainingCfg.validation_stride,
    help="Hold out episode_id %% stride == 0 for model fitting only; at least 2",
  )
  validation.add_argument(
    "--validation-batch-size",
    type=int,
    default=EITTrainingCfg.validation_batch_size,
    help="Validation windows per training group, sampled uniformly with replacement",
  )
  parser.add_argument(
    "--policy-cuda-graphs",
    action="store_true",
    help="Capture a complete actor/critic update for divisible CUDA microbatches; "
    "disabled by --eager, independent of checkpoint hyperparameters",
  )
  parser.add_argument(
    "--policy-updates",
    type=int,
    default=1,
    help="Actor optimizer updates per training group",
  )
  parser.add_argument(
    "--policy-batch-size",
    type=int,
    default=4096,
    help="Replay starts per actor update, sampled with replacement",
  )
  parser.add_argument(
    "--samples",
    type=int,
    choices=(1,),
    default=1,
    help="Legacy option (one rollout per start)",
  )
  parser.add_argument(
    "--policy-microbatch-size",
    type=int,
    default=16,
    help="Expanded start/sample trajectories per backward pass; gradients accumulate "
    "over the full policy batch before one actor update",
  )
  parser.add_argument(
    "--policy-horizon", type=int, default=32, help="Maximum imagined steps per rollout"
  )
  parser.add_argument("--critic-epochs", type=int, default=5)
  parser.add_argument("--critic-minibatches", type=int, default=4)
  parser.add_argument("--critic-microbatch-size", type=int)
  parser.add_argument("--policy-lr", type=float, default=BeliefPolicyLearnerCfg.lr)
  parser.add_argument(
    "--critic-lr", type=float, default=BeliefPolicyLearnerCfg.critic_lr
  )
  parser.add_argument("--exploration", type=float, default=0.1)
  parser.add_argument(
    "--mean-hidden-dims",
    "--hidden-dims",
    dest="mean_hidden_dims",
    type=int,
    nargs="+",
    default=[2048, 2048, 2048],
    help="World model mean hidden widths (--hidden-dims is a legacy alias)",
  )
  parser.add_argument(
    "--cov-hidden-dims",
    type=int,
    nargs="+",
    default=list(ProcessNoiseConfig().hidden_dims),
    help="World model process covariance hidden widths",
  )
  parser.add_argument(
    "--actor-hidden-dims", type=int, nargs="+", default=[2048, 1024, 512, 256]
  )
  parser.add_argument("--critic-hidden-dims", type=int, nargs="+", default=[256, 128])
  parser.add_argument(
    "--film-hidden-dims",
    type=int,
    nargs="+",
    default=list(SuperMimicRunnerCfg.film_hidden_dims),
    help="FiLM hidden widths; v8 keeps the same architecture across all three groups",
  )
  parser.add_argument(
    "--jacobian-backend",
    choices=("increment", "vmap", "eager"),
    default="increment",
    help="Local Jacobian implementation for new runs; resume uses saved settings",
  )
  parser.add_argument("--jacobian-batch-chunk-size", type=int)
  parser.add_argument("--jacobian-chunk-size", type=int)
  parser.add_argument(
    "--cov-fit-transition-jacobian-grad",
    action=argparse.BooleanOptionalAction,
    default=True,
    help="Differentiate F during positive-lambda covariance window fitting",
  )
  parser.add_argument(
    "--policy-transition-jacobian-grad",
    action=argparse.BooleanOptionalAction,
    default=True,
    help="Differentiate F during filtered imagined policy rollouts",
  )
  parser.add_argument("--wandb-project", help="Common runner W&B project")
  parser.add_argument("--lambda-nll", type=float, default=None)
  parser.add_argument("--cov-num-windows", type=int, default=32)
  parser.add_argument("--cov-horizon", type=int, default=16)
  parser.add_argument("--cov-microbatch-size", type=int, default=1)
  parser.add_argument("--cov-validation-windows", type=int, default=8)
  parser.add_argument("--cov-validation-horizon", type=int, default=16)
  parser.add_argument("--run-name", help="Common runner run name")
  args = parser.parse_args()
  prior_settings = {
    name: value
    for name in GaussianStatePrior.names
    if (value := getattr(args, "prior_" + name)) is not None
  }
  for name in ("attitude", "position"):
    values = prior_settings.get(name)
    if isinstance(values, list) and len(values) == 1:
      prior_settings[name] = values[0]
  try:
    configured_prior = GaussianStatePrior.from_settings(prior_settings)
  except ValueError as exc:
    parser.error(str(exc))
  for name in ("mean_hidden_dims", "cov_hidden_dims", "film_hidden_dims"):
    if any(width < 1 for width in getattr(args, name)):
      parser.error(f"--{name.replace('_', '-')} requires positive hidden widths")
  os.environ.setdefault("WANDB_MODE", "offline")
  if os.environ["WANDB_MODE"] not in ("offline", "disabled"):
    parser.error("EIT requires WANDB_MODE=offline or disabled")
  if args.num_envs < 1 or args.max_iterations < 0:
    parser.error("num-envs must be positive and max-iterations nonnegative")
  if any(
    value is not None and value < 1 for value in (args.save_interval, args.log_interval)
  ):
    parser.error("save-interval and log-interval must be positive")
  if args.resume and args.initialization:
    parser.error("resume and initialization are mutually exclusive")
  if args.prepare_initialization and not args.initialization:
    parser.error("--prepare-initialization requires an explicit --initialization path")
  if args.prepare_initialization and args.resume_reference:
    parser.error("--resume-reference requires actual training")
  if not args.prepare_initialization and not args.output:
    parser.error("training requires --output")
  initialization = args.initialization
  if (
    args.initialization
    and not args.prepare_initialization
    and not args.initialization.is_file()
  ):
    parser.error(
      "Explicit --initialization must exist; create it with --prepare-initialization"
    )
  torch.manual_seed(args.seed)
  compile_kernels = (
    torch.device(args.device).type == "cuda"
    and not args.eager
    and os.environ.get("TORCH_COMPILE_DISABLE") != "1"
    and os.environ.get("TORCHDYNAMO_DISABLE") != "1"
  )
  torch.compiler.set_stance("default" if compile_kernels else "force_eager")
  print(
    f"[INFO] EIT execution: {'inductor' if compile_kernels else 'eager'}", flush=True
  )
  task_id = "SuperMimic-GenCoord-G1"
  env_cfg = load_env_cfg(task_id)
  for name in ("iterations", "ls_iterations"):
    value = getattr(args, name)
    if value is not None:
      if value < 0:
        parser.error(f"env.sim.mujoco.{name} must be nonnegative")
      setattr(env_cfg.sim.mujoco, name, value)
  env_cfg.seed = args.seed
  motion = cast(MotionCommandCfg, env_cfg.commands["motion"])
  motion.motion_file = str(Path(args.motion_file).expanduser())
  motion.sampling_mode = "uniform"
  reward_options = {
    name: value
    for name in REWARD_WEIGHTS
    if (value := getattr(args, "reward_" + name)) is not None
  }
  if args.reward_version is not None:
    reward_options["reward_version"] = args.reward_version
  if args.resume:
    saved = torch.load(args.resume, map_location=args.device, weights_only=True)
    EITTraining._check_checkpoint_version(saved)
    runner_cfg = load_runner_cfg({"runner_cfg": saved["runner_config"]})
    for name in prior_settings:
      if configured_prior.settings[name] != runner_cfg.initial_prior.settings[name]:
        parser.error(
          f"--prior-{name.replace('_', '-')} differs from the resume checkpoint"
        )
    if any(getattr(runner_cfg.reward, k) != v for k, v in reward_options.items()):
      parser.error("Explicit reward settings differ from the resume checkpoint")
    assert runner_cfg.estimator_inputs is not None
    if args.group is not None and args.group != runner_cfg.estimator_inputs.group:
      parser.error("--group differs from the resume checkpoint method")
    for name, saved_value in (
      ("policy_version", runner_cfg.estimator_inputs.policy_version),
      ("use_prio_history_for_cov", runner_cfg.process_noise.use_prio_history_for_cov),
      ("xy_std", runner_cfg.xy_std),
      ("heading_std", runner_cfg.heading_std),
      ("heading_dropout_probability", runner_cfg.heading_dropout_probability),
      ("heading_min_hz", runner_cfg.heading_rate_hz[0]),
      ("heading_max_hz", runner_cfg.heading_rate_hz[1]),
    ):
      requested = getattr(args, name)
      if requested is not None and name in ("heading_std", "xy_std"):
        requested = noise_range(requested, name)
        saved_value = noise_range(saved_value, name)
      if requested is not None and requested != saved_value:
        parser.error(f"--{name.replace('_', '-')} differs from the resume checkpoint")
    loop_cfg = EITTrainingCfg(**saved_loop_config(saved))
    policy_cfg = BeliefPolicyLearnerCfg.from_checkpoint(saved["policy_config"])
    num_envs = saved["num_envs"]
    if saved.get("training_seed") is not None:
      env_cfg.seed = saved["training_seed"]
    del saved
  else:
    defaults = SuperMimicRunnerCfg()
    args.group = args.group or "mean"
    mean, cov = model_fit_configs(args)
    runner_cfg = SuperMimicRunnerCfg.for_estimator_inputs(
      args.group,
      reward=TrackingRewardCfg(**reward_options),
      estimator_inputs=EITInputConfig(
        group=args.group,
        residual_actor=args.residual_actor,
        policy_version=args.policy_version or "v9",
        gt_pose_std=(args.gt_rotation_std, args.gt_position_std),
        gt_velocity_std=args.gt_velocity_std,
      ),
      heading_dropout_probability=defaults.heading_dropout_probability
      if args.heading_dropout_probability is None
      else args.heading_dropout_probability,
      heading_rate_hz=(
        defaults.heading_rate_hz[0]
        if args.heading_min_hz is None
        else args.heading_min_hz,
        defaults.heading_rate_hz[1]
        if args.heading_max_hz is None
        else args.heading_max_hz,
      ),
      heading_std=defaults.heading_std
      if args.heading_std is None
      else args.heading_std,
      xy_std=defaults.xy_std if args.xy_std is None else args.xy_std,
      initial_prior=configured_prior,
      dynamics_hidden_dims=tuple(args.mean_hidden_dims),
      actor_hidden_dims=tuple(args.actor_hidden_dims),
      film_hidden_dims=tuple(args.film_hidden_dims),
      critic_hidden_dims=tuple(args.critic_hidden_dims),
      process_noise=ProcessNoiseConfig(
        hidden_dims=tuple(args.cov_hidden_dims),
        use_prio_history_for_cov=bool(args.use_prio_history_for_cov),
      ),
      filter_config=FilterConfig(
        jacobian_backend=args.jacobian_backend,
        jacobian_batch_chunk_size=args.jacobian_batch_chunk_size,
        jacobian_chunk_size=args.jacobian_chunk_size,
      ),
      mean=mean,
      cov=cov,
      buffer_size=args.buffer_size,
      sampling_mode=args.sampling_mode,
      replay_ratio=args.replay_ratio,
    )
    runner_cfg.policy.batch_size = args.policy_microbatch_size
    loop_cfg = EITTrainingCfg(
      max_episode_steps=args.max_episode_steps,
      validation_stride=args.validation_stride,
      validation_batch_size=args.validation_batch_size,
      posterior_save_stride=args.posterior_save_stride,
      store_compact_cov=args.store_compact_cov,
      lambda_nll=args.lambda_nll,
      cov_fit_transition_jacobian_grad=args.cov_fit_transition_jacobian_grad,
      cov_num_windows=args.cov_num_windows,
      cov_horizon=args.cov_horizon,
      cov_microbatch_size=args.cov_microbatch_size,
      cov_validation_windows=args.cov_validation_windows,
      cov_validation_horizon=args.cov_validation_horizon,
    )
    policy_cfg = BeliefPolicyLearnerCfg(
      batch_size=args.policy_batch_size,
      microbatch_size=args.policy_microbatch_size,
      horizon=args.policy_horizon,
      batch_motion_encoder=not args.stepwise_motion_encoder,
      policy_transition_jacobian_grad=args.policy_transition_jacobian_grad,
      num_batches=args.policy_updates,
      critic_epochs=args.critic_epochs,
      critic_minibatches=args.critic_minibatches,
      critic_microbatch_size=args.critic_microbatch_size,
      lr=args.policy_lr,
      critic_lr=args.critic_lr,
      noise=args.exploration,
    )
    num_envs = args.num_envs
  assert runner_cfg.estimator_inputs is not None
  initialization_version = INITIALIZATION_VERSIONS[
    runner_cfg.estimator_inputs.policy_version
  ]
  critic_version = CRITIC_INPUT_VERSION
  if initialization is None and args.resume is None:
    assert runner_cfg.estimator_inputs is not None
    noise_fingerprint = initialization_fingerprint(
      asdict(runner_cfg.estimator_inputs.measurement_noise)
    )[:12]
    if runner_cfg.process_noise.use_prio_history_for_cov:
      noise_fingerprint += "_prio_history"
    initialization = args.output.parent / (
      f"{initialization_version}_{critic_version}_"
      f"noise{noise_fingerprint}_seed{args.seed}{runner_cfg.initial_prior.initialization_suffix}.pt"
    )
  reference_path = None
  if args.resume_reference:
    try:
      reference_path = _reference_path(
        args.resume_reference,
        args.output,
        Path(args.motion_file),
        initialization,
        args.resume,
      )
    except ValueError as error:
      parser.error(str(error))
  runner_cfg.max_iterations = args.max_iterations
  for name in ("wandb_project", "run_name", "save_interval", "log_interval"):
    value = getattr(args, name)
    if value is not None:
      setattr(runner_cfg, name, value)
  motion.sampling_mode = (
    "external" if runner_cfg.sampling_mode == "return" else runner_cfg.sampling_mode
  )
  configure_estimator_env_cfg(env_cfg, max_episode_steps=loop_cfg.max_episode_steps)
  configure_tracking_reward(env_cfg, runner_cfg.reward)
  env = create_env(env_cfg, num_envs, args.device)
  try:
    runner = SuperMimicRunner(
      env, runner_cfg, task_id, device=args.device, compile_eit=compile_kernels
    )
    training = EITTraining(
      runner,
      loop_cfg,
      policy_cfg,
      policy_cuda_graphs=args.policy_cuda_graphs and not args.eager,
    )
    if reference_path is not None:
      from supermimic.runners.eit_resume_reference import write_live_reference

      def capture_live_reference(pending_checkpoint, state):
        if state["collected_steps"] == args.max_iterations:
          write_live_reference(training, pending_checkpoint, state, reference_path)

      training.before_checkpoint_commit = capture_live_reference
    if not args.resume:
      assert initialization is not None
      expected_digest = None
      if args.prepare_initialization or (
        args.initialization is None and not initialization.exists()
      ):
        initial = training.initialization_bundle()
        if args.prepare_initialization:
          expected_digest = _preparation_fingerprint(initial)
        if not initialization.exists():
          initialization.parent.mkdir(parents=True, exist_ok=True)
          with NamedTemporaryFile(
            dir=initialization.parent, delete_on_close=False
          ) as stream:
            torch.save(initial, stream)
            stream.close()
            try:
              os.link(stream.name, initialization)
            except FileExistsError:
              pass
        del initial
      if initialization.is_file():
        initial = torch.load(
          initialization, map_location=args.device, weights_only=True
        )
      else:
        raise ValueError(f"Initialization path is not a file: {initialization}")
      training.load_initialization(initial)
      if args.prepare_initialization:
        if _preparation_fingerprint(initial) != expected_digest:
          raise ValueError(
            "Existing initialization differs from the requested seed or configuration"
          )
        print(f"EIT_INITIALIZATION {training.initialization_digest} {initialization}")
        return
    training.run(args.max_iterations, args.output, resume=args.resume)
  finally:
    env.close()


if __name__ == "__main__":
  main()
