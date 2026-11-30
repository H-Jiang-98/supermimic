"""Persistent multi-clip tracking runtime with device-side failure isolation."""

from __future__ import annotations

from dataclasses import fields

import torch

from supermimic.belief import BeliefState
from supermimic.utils.lie_state import LieState
from supermimic.validation.config import scenario_seed


def noise_block(cfg, scenarios, frames, measurement, device):
  """CPU draws preserve the original sequence of contiguous 1x64 calls."""
  std = measurement.standard_deviations(29, device="cpu", dtype=torch.float32)
  result = torch.empty(frames, len(scenarios), 64)
  for row, (sha, context) in enumerate(scenarios):
    generator = torch.Generator().manual_seed(
      scenario_seed(cfg.evaluation_seed, sha, context, "sensor")
    )
    # 64 is an exact CPU normal-vector block. Tested against framewise draws.
    result[:, row] = torch.randn(frames, 64, generator=generator) * std
  return result.to(device)


def select_state(mask, state, fallback):
  return LieState(
    *(
      torch.where(
        mask.reshape(-1, *([1] * (value.ndim - 1))),
        value,
        getattr(fallback, field.name),
      )
      for field in fields(state)
      for value in (getattr(state, field.name),)
    )
  )


def isolate_belief(mask, belief, fallback):
  return BeliefState(
    select_state(mask, belief.mean, fallback.mean),
    covariance_sqrt=torch.where(
      mask[:, None, None], belief.covariance_sqrt, fallback.covariance_sqrt
    ),
  )


class CapturedFilter:
  """Replay the unchanged square-root/Jacobian kernels with stable CUDA buffers.

  Capture happens during explicit compilation checks/warmup, before timing.
  Inputs are copied each call; returned buffers remain valid until the next call.
  """

  def __init__(self, estimator):
    self.estimator = estimator
    self.graph = None

  def __call__(
    self, mean, lower, action, context, measurement, *, measurement_std, history=None
  ):
    incoming = [getattr(mean, f.name) for f in fields(mean)] + [
      lower,
      action,
      context,
      measurement,
    ]
    if history is not None:
      incoming.append(history)
    if self.graph is None:
      self.buffers = [value.clone() for value in incoming]
      # Graph inputs allocated outside capture must remain owned for its lifetime.
      self.measurement_std = measurement_std.clone()
      static_mean = LieState(*self.buffers[:6])

      def run():
        return self.estimator.predict_correct_kernel(
          static_mean,
          *self.buffers[6:10],
          measurement_std=self.measurement_std,
          **({"history": self.buffers[10]} if history is not None else {}),
        )

      stream = torch.cuda.Stream(device=lower.device)
      stream.wait_stream(torch.cuda.current_stream(lower.device))
      with torch.cuda.stream(stream):
        for _ in range(3):
          run()
      torch.cuda.current_stream(lower.device).wait_stream(stream)
      self.graph = torch.cuda.CUDAGraph()
      with torch.cuda.graph(self.graph, stream=stream):
        self.result = run()
    for target, value in zip(self.buffers, incoming, strict=True):
      target.copy_(value)
    self.measurement_std.copy_(measurement_std)
    self.graph.replay()
    return self.result
