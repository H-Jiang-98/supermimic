"""Scene identity, chunk boundaries, isolation and heterogeneous clip execution."""

import torch

from supermimic.estimator_inputs import GaussianMeasurementConfig, sample_proprio
from supermimic.validation.batched import (
  noise_block,
)
from supermimic.validation.config import StudyConfig, scenario_seed


def test_noise_blocks_exactly_match_framewise_streams_and_capacity():
  cfg = StudyConfig()
  measurement = GaussianMeasurementConfig()
  scenes = [("one", 0), ("two", 8), ("one", 15)]
  block = noise_block(cfg, scenes, 267, measurement, "cpu")
  for row, (sha, context) in enumerate(scenes):
    g = torch.Generator().manual_seed(
      scenario_seed(cfg.evaluation_seed, sha, context, "sensor")
    )
    old = torch.stack(
      [
        sample_proprio(torch.zeros(1, 93), measurement, generator=g)[0, :64]
        for _ in range(267)
      ]
    )
    torch.testing.assert_close(block[:, row], old, atol=0, rtol=0)
  solo = noise_block(cfg, [scenes[1]], 267, measurement, "cpu")
  torch.testing.assert_close(block[:, 1], solo[:, 0], atol=0, rtol=0)
