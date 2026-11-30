"""Distribution, differentiation and lifecycle checks for stochastic dynamics."""

from dataclasses import replace

import pytest
import torch

from supermimic.models import Dynamics, ProcessNoiseConfig
from supermimic.representations import GenCoordRepresentation


def make_dynamics(*, stochastic=True, dtype=torch.float64, history=False):
  representation = GenCoordRepresentation(29, torch.zeros(29, dtype=dtype))
  representation.dt = 0.02
  representation.substep_coeff = 0.6
  model = Dynamics(
    representation,
    29,
    2,
    torch.full((29,), 0.5, dtype=dtype),
    torch.zeros(29, dtype=dtype),
    (16,),
    process_noise=ProcessNoiseConfig(
      hidden_dims=(12,), use_prio_history_for_cov=history
    )
    if stochastic
    else None,
  ).to(dtype=dtype)
  model.eval()
  return model, representation


def model_inputs(representation, batch=2, dtype=torch.float64):
  state = torch.zeros(batch, 71, dtype=dtype)
  state[:, 2] = 0.8
  state[:, 3:7] = torch.tensor([0.9, 0.1, -0.2, 0.3], dtype=dtype)
  state[:, 3:7] /= state[:, 3:7].norm(dim=-1, keepdim=True)
  state[:, 36:42] = torch.tensor([0.3, -0.1, 0.02, 0.1, 0.2, -0.1], dtype=dtype)
  return (
    representation.represent(state),
    torch.full((batch, 29), 0.12, dtype=dtype),
    representation.extract_aux_state(state),
    torch.full((batch, 2), 0.1, dtype=dtype),
  )


def test_distribution_preserves_mean_and_initial_physical_scale():
  torch.manual_seed(17)
  legacy, representation = make_dynamics(stochastic=False)
  torch.manual_seed(17)
  stochastic, _ = make_dynamics()
  args = model_inputs(representation)
  for name, parameter in legacy.named_parameters():
    torch.testing.assert_close(parameter, dict(stochastic.named_parameters())[name])
  expected = legacy(*args)
  aux, rep, lower = stochastic.distribution(*args)
  # The native matrix path and retained quaternion reference implement the
  # same integration, with different floating-point roundoff.
  torch.testing.assert_close(aux, expected[0], atol=3e-10, rtol=3e-10)
  torch.testing.assert_close(rep, expected[1], atol=3e-10, rtol=3e-10)
  actual_mean = stochastic(*args)
  torch.testing.assert_close(aux, actual_mean[0], atol=0, rtol=0)
  torch.testing.assert_close(rep, actual_mean[1], atol=0, rtol=0)
  std = stochastic.process_noise_config.standard_deviations(dtype=lower.dtype)
  torch.testing.assert_close(
    lower, torch.diag(std).expand(2, 70, 70), rtol=1e-6, atol=1e-9
  )
  assert (
    len(
      [p for name, p in stochastic.named_parameters() if name.startswith("noise_head")]
    )
    > 0
  )
  with pytest.raises(ValueError, match="ProcessNoiseConfig"):
    legacy.distribution(*args)


def test_deterministic_checkpoint_preserves_existing_quaternion_format():
  source, representation = make_dynamics(stochastic=False)
  checkpoint = source.checkpoint()
  assert checkpoint["metadata"]["format_version"] == "stochastic_dynamics_v2"
  assert checkpoint["metadata"]["integration"]["version"] == "quaternion_v1"
  restored, _ = make_dynamics(stochastic=False)
  restored.load_checkpoint(checkpoint)
  assert restored.model_version == source.model_version
  args = model_inputs(representation)
  for expected, actual in zip(source(*args), restored(*args), strict=True):
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)


def test_model_version_detects_parameter_and_normalizer_updates_and_checkpoint_restore():
  model, representation = make_dynamics()
  original = model.model_version
  assert model.model_version == original
  checkpoint = model.checkpoint()
  assert checkpoint["metadata"]["format_version"] == "stochastic_dynamics_v3"
  with torch.no_grad():
    model.mlp[-1].bias.add_(0.001)
  assert model.model_version != original
  model.load_checkpoint(checkpoint)
  assert model.model_version == original
  # Explicit normalizer updates change the prediction and therefore the version.
  args = model_inputs(representation)
  model.state_normalizer.train()
  model.state_normalizer.update(args[0])
  assert model.model_version != original
  model.load_checkpoint(checkpoint)
  restored, _ = make_dynamics()
  restored.load_checkpoint(checkpoint)
  for expected, actual in zip(
    model.distribution(*args), restored.distribution(*args), strict=True
  ):
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)
  wrong = dict(checkpoint)
  wrong["metadata"] = dict(checkpoint["metadata"], tangent_version="other")
  with pytest.raises(ValueError, match="layout mismatch"):
    restored.load_checkpoint(wrong)
  original_restored_version = restored.model_version
  wrong_weights = dict(checkpoint["state_dict"])
  wrong_weights["mlp.3.bias"] = wrong_weights["mlp.3.bias"] + 1.0
  with pytest.raises(ValueError, match="content does not match"):
    restored.load_checkpoint(dict(checkpoint, state_dict=wrong_weights))
  assert restored.model_version == original_restored_version
  wrong_weights["mlp.3.bias"] = wrong_weights["mlp.3.bias"][:-1]
  with pytest.raises(ValueError, match="Invalid Dynamics checkpoint tensor"):
    restored.load_checkpoint(dict(checkpoint, state_dict=wrong_weights))
  assert restored.model_version == original_restored_version
  legacy, _ = make_dynamics(stochastic=False)
  with pytest.raises(RuntimeError, match="Missing key"):
    restored.load_state_dict(legacy.state_dict())


@pytest.mark.parametrize(
  "kwargs",
  [
    {"diagonal_floor": 0.0},
    {"diagonal_floor": float("nan")},
    {"initial_std": (0.01,)},
    {"initial_std": (float("inf"),) * 6},
    {"hidden_dims": (0,)},
  ],
)
def test_process_noise_configuration_rejects_invalid_scales(kwargs):
  with pytest.raises(ValueError):
    replace(ProcessNoiseConfig(), **kwargs)


def test_cov_history_changes_only_process_factor():
  model, rep = make_dynamics(history=True)
  args = model_inputs(rep)
  history = torch.randn(2, 5, 102, dtype=torch.float64)
  with torch.no_grad():
    model.noise_head[-1].weight.normal_(std=0.01)
  a, b, factor = model.distribution(*args, history)
  history[..., 93:] += 10
  torch.testing.assert_close(model.distribution(*args, history)[2], factor)
  history[:, 0, :93] += 1
  aa, bb, other = model.distribution(*args, history)
  torch.testing.assert_close(aa, a)
  torch.testing.assert_close(bb, b)
  assert not torch.equal(other, factor)
  with pytest.raises(ValueError, match="requires actor"):
    model.distribution(*args)
