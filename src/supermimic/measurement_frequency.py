"""External measurement rates for the 50 Hz EIT control loop."""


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
  return lo, hi


def study_frequencies(value):
  values = value if isinstance(value, list) else [value]
  rates = sorted(map(measurement_hz, values))
  if not rates or len(set(rates)) != len(rates):
    raise ValueError("study.external_measurement_hz requires distinct, nonempty rates")
  return rates
