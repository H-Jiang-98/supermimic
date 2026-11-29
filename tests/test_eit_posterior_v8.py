import numpy as np

from supermimic.validation.posterior_v8_report import calibration_row, score


def test_world_projection_wrapping_and_terminal_support():
  data = np.zeros((3, 81), np.float32)
  for start, angle in ((0, -179), (15, 179)):
    yaw = np.deg2rad(angle)
    c, s = np.cos(yaw), np.sin(yaw)
    data[:, start : start + 9] = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]]).flatten()
  # Unequal right-local position standard deviations test world projection.
  L = np.diag([0.01, 0.02, 0.03, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6])
  data[:, 30:75] = L[np.tril_indices(9)]
  data[:, 24] = 1
  data[2, 24] = 3
  data[0, 75:81] = [1, 1, 1, np.deg2rad(179), 0.03, np.deg2rad(-179)]
  metrics, cal, packet, events, ages = score(data, 0.02, 5, 0.05)
  x, y, yaw = [calibration_row(row) for row in cal[-3:]]
  assert x["frames"] == 2 and x["bias"] == -100 and y["bias"] == 0
  np.testing.assert_allclose(x["mean_sigma"], 100 * np.hypot(0.1 * c, 0.2 * s))
  np.testing.assert_allclose(yaw["rmse"], 2, atol=1e-5)
  assert packet["fused"] == 1 and 0 in ages and events["before"][0] == 1
  np.testing.assert_allclose(
    packet["nis_sum"], np.deg2rad(2) ** 2 / (0.03**2 + 0.05**2), rtol=1e-4
  )
  assert metrics["posterior_xy_fde_m"] == 2
  assert not any("relative" in k for k in metrics)


def test_vertical_heading_keeps_xy_and_zero_hz_has_no_packets():
  data = np.zeros((3, 81), np.float32)
  vertical = np.array([[0, 0, 1], [0, 1, 0], [-1, 0, 0]])
  data[:, :9] = data[:, 15:24] = vertical.flatten()
  data[:, 30:75] = np.eye(9)[np.tril_indices(9)]
  metrics, cal, packet, _, ages = score(data, 0.02, 0, 0.05)
  assert cal[-3, 0] == 2 and cal[-2, 0] == 2 and cal[-1, 0] == 0
  assert np.isnan(metrics["xy_yaw_nees_per_dim"])
  assert packet["fused"] == 0 and set(ages) == {-1}


def test_nis_uses_the_recorded_std_for_each_fused_packet():
  for width, std_column in ((82, 81), (86, 84)):
    data = np.zeros((4, width), np.float32)
    data[:, :9] = data[:, 15:24] = np.eye(3).ravel()
    data[:, 30:75] = np.eye(9)[np.tril_indices(9)]
    data[:2, 75:78] = 1
    data[:2, 79:81] = [0.1, 0.3]
    data[:3, std_column] = [0.02, 0.2, 0.1]
    _, _, packet, _, _ = score(data, 0.02, 50, [0.02, 0.2])
    expected = np.sum(0.3**2 / (0.1**2 + np.square([0.02, 0.2])))
    np.testing.assert_allclose(packet["nis_sum"], expected, rtol=1e-6)
