"""External sensing configuration for EIT training and evaluation."""

import math


def noise_range(value, name):
  """Canonical TOML representation: one fixed std or two uniform endpoints."""
  values = value if isinstance(value, (tuple, list)) else [value]
  if (
    len(values) not in (1, 2)
    or any(
      type(x) not in (int, float) or not math.isfinite(x) or x <= 0 for x in values
    )
    or values[0] > values[-1]
  ):
    raise ValueError(
      f"{name} requires one or two ordered, finite, positive standard deviations"
    )
  return [float(values[0])] if values[0] == values[-1] else list(map(float, values))


def study_noise(settings):
  return {
    name: noise_range(settings.get(name, default), name)
    for name, default in (("heading_std", 0.08), ("xy_std", 0.05))
  }


def measurement_hz(value):
  if type(value) not in (int, float) or not 0 <= value <= 50:
    raise ValueError("external_measurement_hz must contain numbers between 0 and 50 Hz")
  # Keep integer labels and historical study identities stable across TOML types.
  return int(value) if value == int(value) else value


def training_frequency_range(value):
  if not isinstance(value, list):
    hz = measurement_hz(value)
    return hz, hz
  if len(value) != 2:
    raise ValueError("training.external_measurement_hz expects a rate or [min, max]")
  lo, hi = map(measurement_hz, value)
  if lo > hi:
    raise ValueError("training.external_measurement_hz requires min <= max")
  if lo == 0 < hi:
    raise ValueError(
      "training.external_measurement_hz requires a positive lower bound for log-uniform sampling"
    )
  return lo, hi


def study_frequencies(value):
  values = value if isinstance(value, list) else [value]
  rates = sorted(map(measurement_hz, values))
  if not rates or len(set(rates)) != len(rates):
    raise ValueError("study.external_measurement_hz requires distinct, nonempty rates")
  return rates


def single_study_frequency(settings):
  if "external_measurement_hz" not in settings:
    return None
  rates = study_frequencies(settings["external_measurement_hz"])
  if len(rates) != 1:
    raise ValueError("This evaluation requires a single measurement frequency")
  return rates[0]
