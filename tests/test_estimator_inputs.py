"""Geometry/information-permission tests without a running simulator."""

import json
from dataclasses import replace
from unittest.mock import patch

import pytest
import torch

from supermimic.estimator_inputs import (
  EITInputConfig,
  GaussianMeasurementConfig,
  ReferenceWindow,
  RpvState,
  _measurement_tensors,
  apply_alignment,
  create_episode_alignment,
  encode_covariance,
  sample_proprio,
)
from supermimic.utils.lie_state import skew


def _inputs(batch=2, dtype=torch.float64):
  generator = torch.Generator().manual_seed(39)

  def rand(*shape):
    return torch.randn(*shape, dtype=dtype, generator=generator)

  state = RpvState(
    torch.matrix_exp(skew(rand(batch, 3))), rand(batch, 3), rand(batch, 3)
  )
  reference = ReferenceWindow(
    rand(batch, 10, 29),
    rand(batch, 10, 29),
    torch.matrix_exp(skew(rand(batch, 10, 3))),
    rand(batch, 10, 3),
    rand(batch, 10, 3),
  )
  factor = rand(batch, 9, 9)
  covariance = factor @ factor.transpose(-1, -2) + torch.eye(9, dtype=dtype) * 0.1
  return state, reference, covariance


def test_config_roundtrip_and_permissions():
  for group in ("gt", "mean", "belief"):
    config = EITInputConfig(group=group)
    restored = EITInputConfig.from_dict(json.loads(json.dumps(config.to_dict())))
    assert restored == config
    assert config.uses_posterior == (group != "gt")
    assert config.uses_uncertainty == (group == "belief")
    assert config.critic_uses_belief == (group != "gt")
    assert replace(config, mode="eval").uses_posterior
  with pytest.raises(ValueError, match="version"):
    EITInputConfig.from_dict({"group": "A"})
  with pytest.raises(ValueError, match="version"):
    EITInputConfig(version="old")


@pytest.mark.parametrize("version", [None, "v4", "v5", "v6", "v7"])
def test_checkpoint_requires_supported_explicit_policy_version(version):
  bundle = EITInputConfig().to_dict()
  if version is None:
    del bundle["policy_version"]
  else:
    bundle["policy_version"] = version
  with pytest.raises(ValueError, match="v8 or v9"):
    EITInputConfig.from_dict(bundle)


@pytest.mark.parametrize(
  "name",
  ["gravity_std", "angular_velocity_std", "joint_position_std", "joint_velocity_std"],
)
@pytest.mark.parametrize("invalid", [0.0, -0.1, float("nan"), float("inf")])
def test_invalid_measurement_noise_identifies_field_in_config_and_checkpoint(
  name, invalid
):
  with pytest.raises(ValueError, match=name):
    GaussianMeasurementConfig(**{name: invalid})
  saved = EITInputConfig().to_dict()
  saved["measurement_noise"][name] = invalid
  with pytest.raises(ValueError, match=name):
    EITInputConfig.from_dict(saved)


@pytest.mark.parametrize("value", [1e-30, 1e20])
def test_noise_variance_is_representable_at_the_point_of_use(value):
  config = GaussianMeasurementConfig(joint_velocity_std=value)
  assert config.covariance(29, dtype=torch.float64)[-1, -1] > 0
  with pytest.raises(ValueError, match="joint_velocity_std.*float32"):
    sample_proprio(torch.zeros(1, 93), config)
  with pytest.raises(ValueError, match="joint_velocity_std.*float32"):
    config.covariance(29, dtype=torch.float32)


def test_noise_cache_isolated_from_callers_and_usable_after_inference():
  config = GaussianMeasurementConfig(gravity_std=0.1234)
  with torch.inference_mode():
    config.standard_deviations(4).zero_()
    config.covariance(4).zero_()
  std, variance = config._tensors(4, device="cpu", dtype=torch.float32)
  assert not torch.is_inference(std) and (std > 0).all()
  torch.testing.assert_close(config.covariance(4).diag(), variance)
  differentiable = torch.ones_like(std, requires_grad=True)
  torch.testing.assert_close(
    torch.autograd.grad((differentiable * std).sum(), differentiable)[0], std
  )


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("operation", ["sampling", "covariance"])
def test_noise_cache_supports_repeated_higher_order_transforms(dtype, operation):
  config = GaussianMeasurementConfig()
  if operation == "sampling":
    value = torch.ones(93, dtype=dtype)
    expected = 2 * torch.eye(93, dtype=dtype)

    def objective(value):
      return sample_proprio(value, config).square().sum()

    hessian = torch.func.jacrev(torch.func.jacrev(objective))
  else:
    value = torch.ones(64, dtype=dtype)
    expected = 2 * config.covariance(29, dtype=dtype).square()

    def objective(value):
      covariance = config.covariance(29, device=value.device, dtype=value.dtype)
      return (covariance @ value).square().sum()

    hessian = torch.func.hessian(objective)

  # The first transformed call must create the constants, without prior warmup.
  _measurement_tensors.cache_clear()
  for _ in range(3):
    torch.testing.assert_close(hessian(value), expected)

  # Constants first requested by torch.func also remain usable by ordinary AD.
  covariance = config.covariance(29, dtype=dtype)
  sample = torch.ones(64, dtype=dtype, requires_grad=True)
  gradient = torch.autograd.grad((covariance @ sample).sum(), sample)[0]
  torch.testing.assert_close(gradient, covariance.diag())


@pytest.mark.parametrize("kind", ["zero", "reflection"])
def test_injected_and_reference_rotations_must_belong_to_so3(kind):
  state, reference, cov = _inputs(dtype=torch.float32)
  invalid = (
    torch.zeros_like(state.rotation) if kind == "zero" else state.rotation.clone()
  )
  if kind == "reflection":
    invalid[:, :, 0].neg_()
  with pytest.raises(ValueError, match="Rotation"):
    create_episode_alignment(replace(state, rotation=invalid), state)


@pytest.mark.parametrize("invalid", ["negative", "correlation", "deterministic"])
def test_large_unrelated_variance_cannot_mask_invalid_actor_covariance(invalid):
  cov = torch.eye(9) * 1e-4
  cov[8, 8] = 100
  if invalid == "negative":
    cov[0, 0] *= -1
  elif invalid == "correlation":
    cov[0, 1] = cov[1, 0] = 2e-4
  else:
    cov[0, 0] = 0
    cov[0, 1] = cov[1, 0] = 1e-10
  with pytest.raises(ValueError, match="semidefinite"):
    encode_covariance(cov)


def test_horizontal_invariance_and_fixed_episode_alignment():
  state, reference, covariance = _inputs()
  initial_ref = RpvState(
    reference.rotation[:, 0], reference.position[:, 0], reference.velocity[:, 0]
  )
  alignment = create_episode_alignment(state, initial_ref)
  aligned = apply_alignment(reference, alignment)
  torch.testing.assert_close(aligned.position[:, 0, :2], state.position[:, :2])
  torch.testing.assert_close(aligned.position[..., 2], reference.position[..., 2])
  torch.testing.assert_close(
    aligned.velocity,
    (alignment.rotation[:, None] @ reference.velocity.unsqueeze(-1)).squeeze(-1),
  )
  # Applying the fixed transform again gives the same results and never mutates source.
  torch.testing.assert_close(
    apply_alignment(reference, alignment).position, aligned.position, atol=0, rtol=0
  )


def test_encoding_extreme_variance_correlation_and_invalid_covariance():
  _, _, covariance = _inputs(dtype=torch.float32)
  encoded = encode_covariance(covariance)
  assert encoded.shape == (2, 45)
  torch.testing.assert_close(
    encoded[:, :9], covariance.diagonal(dim1=-2, dim2=-1).sqrt().log()
  )
  assert torch.isfinite(encode_covariance(torch.zeros_like(covariance))).all()
  strong = torch.ones(2, 9, 9) + torch.eye(9) * 1e-5
  assert torch.isfinite(encode_covariance(strong)).all()
  for bad in (
    covariance * float("nan"),
    -torch.eye(9),
    torch.eye(9).index_fill(0, torch.tensor([0]), 10.0),
  ):
    with pytest.raises(ValueError):
      encode_covariance(bad)


def test_gaussian_noise_distribution_and_known_action_channels():
  config = GaussianMeasurementConfig()
  generator = torch.Generator().manual_seed(93)
  clean = torch.zeros(50000, 93)
  clean[:, 64:] = torch.linspace(-2, 2, 29)
  noisy = sample_proprio(clean, config, generator=generator)
  torch.testing.assert_close(noisy[:, 64:], clean[:, 64:], atol=0, rtol=0)
  std = config.standard_deviations(29)
  assert torch.all(noisy[:, :64].mean(0).abs() < std * 0.025)
  torch.testing.assert_close(noisy[:, :64].var(0), std.square(), rtol=0.025, atol=1e-9)
  torch.testing.assert_close(config.covariance(29).diagonal(), std.square())
  # Additive Gaussian gravity is intentionally not normalized back to the sphere.
  assert (noisy[:, :3].norm(dim=-1) - 1).abs().mean() > 0.9


@pytest.mark.parametrize("dtype", (torch.float32, torch.float64))
def test_zero_covariance_encoding_has_finite_gradients(dtype):
  covariance = torch.zeros(2, 9, 9, dtype=dtype, requires_grad=True)
  features = encode_covariance(covariance)
  features.sum().backward()
  assert torch.isfinite(features).all()
  assert torch.isfinite(covariance.grad).all()
  # A materially negative variance cannot be hidden by the standard-deviation
  # floor; the PSD validation runs before the feature clamp.
  invalid = torch.eye(9, dtype=dtype)
  invalid[0, 0] = -1e-4
  with pytest.raises(ValueError, match="positive semidefinite"):
    encode_covariance(invalid)


def test_default_measurement_three_sigma_matches_uniform_bounds():
  config = GaussianMeasurementConfig()
  bounds = torch.tensor([0.05] * 3 + [0.2] * 3 + [0.01] * 29 + [0.5] * 29)
  torch.testing.assert_close(3 * config.standard_deviations(29), bounds)
  torch.testing.assert_close(config.covariance(29).diag(), (bounds / 3).square())
  clean = torch.zeros(1, 93)
  # Explicit standard-normal samples also check that Gaussian tails are not clipped.
  with patch("torch.randn", return_value=torch.full((1, 64), 4.0)):
    noisy = sample_proprio(clean, config)
  torch.testing.assert_close(noisy[:, :64], (bounds * (4 / 3)).unsqueeze(0))
  torch.testing.assert_close(noisy[:, 64:], clean[:, 64:])
