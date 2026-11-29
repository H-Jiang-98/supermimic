"""Online C square-root filter and independently loaded actors, at one frame boundary."""

from __future__ import annotations

from pathlib import Path

import torch

from supermimic.belief import BeliefState
from supermimic.estimator_inputs import sample_proprio
from supermimic.scripts.eval_eit import evaluation_env_config
from supermimic.utils.lie_state import LieState
from supermimic.validation.config import scenario_seed


def make_env_config(cfg, motion):
  env_cfg = evaluation_env_config(Path(motion), cfg.evaluation_seed)
  env_cfg.sim.mujoco.iterations = cfg.iterations
  env_cfg.sim.mujoco.ls_iterations = cfg.ls_iterations
  env_cfg.auto_reset = False
  # Separate failure monitoring: auto_reset=False alone prohibits further steps
  # after any done, so no term in the live manager may raise done.
  failure_terms = {k: v for k, v in env_cfg.terminations.items() if not v.time_out}
  env_cfg.terminations = {}
  return env_cfg, failure_terms


def full_clip_step(raw, command, actions, active, parked_qpos, monitor):
  """Same physics/forward/sense/observation order as ManagerBasedRlEnv.step.

  Only valid for the frozen study: no live terminations, interval/step events,
  recorders or resampling. Training/play continue to use the normal step method.
  """
  raw.action_manager.process_action(actions)
  raw.sim.data.qpos.copy_(torch.where(active[:, None], raw.sim.data.qpos, parked_qpos))
  raw.sim.data.qvel.copy_(torch.where(active[:, None], raw.sim.data.qvel, 0))
  raw.sim.data.qacc_warmstart.copy_(
    torch.where(active[:, None], raw.sim.data.qacc_warmstart, 0)
  )
  for _ in range(raw.cfg.decimation):
    raw._sim_step_counter += 1
    raw.action_manager.apply_action()
    raw.scene.write_data_to_sim()
    raw.sim.step()
    raw.scene.update(dt=raw.physics_dt)
  raw.episode_length_buf += 1
  raw.common_step_counter += 1
  # Keep ended, padded and numerically failed slots finite, including velocities
  # and the integrator's warm start. No host-side nonzero()/index extraction.
  raw.sim.data.qpos.copy_(torch.where(active[:, None], raw.sim.data.qpos, parked_qpos))
  raw.sim.data.qvel.copy_(torch.where(active[:, None], raw.sim.data.qvel, 0))
  raw.sim.data.qacc_warmstart.copy_(
    torch.where(active[:, None], raw.sim.data.qacc_warmstart, 0)
  )
  raw.sim.forward()
  # Training checks the post-physics state against the outgoing command.
  monitor.compute()
  command._update_command()
  raw.sim.sense()
  raw.obs_buf = {
    name: raw.observation_manager.compute_group(name, update_history=True)
    for name in ("actor", "full_state")
  }
  raw.observation_manager._obs_buffer = raw.obs_buf
  return raw.obs_buf


class PairedSensors:
  """CPU streams per context, independent of device, batching and actor group."""

  def __init__(self, cfg, sha, ids, measurement_config):
    self.config = measurement_config
    self.generators = [
      torch.Generator().manual_seed(
        scenario_seed(cfg.evaluation_seed, sha, i, "sensor")
      )
      for i in ids
    ]

  def sample(self, clean):
    cpu = clean.detach().cpu()
    return torch.cat(
      [
        sample_proprio(cpu[i : i + 1], self.config, generator=g)
        for i, g in enumerate(self.generators)
      ]
    ).to(clean.device)


def paired_prior(cfg, sha, ids, truth, factory):
  cpu = truth.to("cpu")
  priors = [
    factory.sample(
      cpu.index(slice(i, i + 1)),
      generator=torch.Generator().manual_seed(
        scenario_seed(cfg.evaluation_seed, sha, context, "prior")
      ),
    )
    for i, context in enumerate(ids)
  ]
  return BeliefState(
    LieState.from_full(torch.cat([p.mean.to_full() for p in priors])),
    covariance_sqrt=torch.cat([p.covariance_sqrt for p in priors]),
  ).to(truth.position.device)
