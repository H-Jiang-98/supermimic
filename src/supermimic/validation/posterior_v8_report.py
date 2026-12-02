"""Offline calibration, packet timing and start-aligned odometry for v8."""

# PyTorch dynamically re-exports public tensor operations.
# pyright: reportPrivateImportUsage=false

from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from functools import partial

import numpy as np
import torch

from supermimic.belief import BeliefState
from supermimic.utils.lie_state import MIN_HEADING_HORIZONTAL_SQUARED, LieState
from supermimic.validation.config import atomic_json
from supermimic.validation.metrics import posterior_values_kernel
from supermimic.validation.nominal import Scenario, read_episode
from supermimic.validation.nominal_plots import error_scale, figure, finish, frequency_ticks
from supermimic.validation.nominal_posterior import FIELDS, posterior_sample
from supermimic.validation.nominal_posterior_report import (
  COMPONENTS,
  intrinsic_error,
  marginal_values,
  normalized_nees,
)
from supermimic.validation.nominal_report import (
  bootstrap_weights,
  load_manifest,
  write_csv,
)
from supermimic.validation.posterior_v8 import HEADING_WIDTH, PLANAR_WIDTH, read_states

COMP = (*COMPONENTS, "World x", "World y", "Yaw")
UNIT = ("cm", "deg", "deg", "m/s", "m/s", "m/s", "cm", "cm", "deg")
AGE_EDGES = np.array([0, 0.1, 0.2, 0.5, 1, 2, np.inf])


def wrap(x):
  return np.arctan2(np.sin(x), np.cos(x))


def state(block):
  data = torch.from_numpy(block).double()
  empty = data[:, :0]
  return LieState(
    data[:, :9].reshape(-1, 3, 3),
    data[:, 9:12],
    data[:, 12:15],
    data[:, 9:12] * 0,
    empty,
    empty,
  )


def chart(rotation):
  x, y = rotation[:, 0, 0], rotation[:, 1, 0]
  h = x * x + y * y
  valid = h > MIN_HEADING_HORIZONTAL_SQUARED
  yaw = np.where(valid, np.arctan2(y, x), np.nan)
  denom = np.where(valid, h, np.nan)
  jac = np.column_stack(
    (
      0 * x,
      (y * rotation[:, 0, 2] - x * rotation[:, 1, 2]) / denom,
      (x * rotation[:, 1, 1] - y * rotation[:, 0, 1]) / denom,
    )
  )
  return yaw, jac


def sumstats(error, sigma):
  acc = error[np.isfinite(error)]
  good = np.isfinite(error) & np.isfinite(sigma)
  e, s = error[good], sigma[good]
  return np.array(
    [
      len(acc),
      acc.sum(),
      acc @ acc,
      len(e),
      s.sum(),
      (abs(e) <= s).sum(),
      (abs(e) <= 2 * s).sum(),
    ],
    dtype=float,
  )


def calibration_row(values):
  n, sx, sq, k, sig, one, two = values
  return dict(
    frames=int(n),
    valid=int(k),
    bias=sx / n if n else None,
    rmse=np.sqrt(sq / n) if n else None,
    mean_sigma=sig / k if k else None,
    coverage1_pct=100 * one / k if k else None,
    coverage2_pct=100 * two / k if k else None,
  )


def distances(path, truth, length):
  delta = path - truth
  d = np.linalg.norm(delta, axis=1)
  return (
    np.sqrt(np.mean(d * d)),
    d[-1],
    100 * d[-1] / length if length > 1 else np.nan,
  )


def score(data, dt, hz, heading_std):
  # Only the n control states contribute to posterior calibration.
  truth, mean = state(data[:-1, :15]), state(data[:-1, 15:30])
  n = len(data) - 1
  lower = np.zeros((n, 9, 9))
  i, j = np.tril_indices(9)
  lower[:, i, j] = data[:-1, 30:75]
  if np.any(lower[:, range(9), range(9)] <= 0):
    raise ValueError("Nonpositive root covariance factor")
  belief = BeliefState(mean, covariance_sqrt=torch.from_numpy(lower))
  raw = posterior_sample(truth, belief).numpy()
  offset = 0
  fields = {}
  for name, shape in FIELDS.items():
    width = int(np.prod(shape))
    fields[name] = raw[:, offset : offset + width].reshape(n, *shape)
    offset += width
  _, _, local_error, local_std = marginal_values(fields)
  local_nees = normalized_nees(intrinsic_error(fields), fields["intrinsic_cov_lower"])
  truth_yaw, _ = chart(truth.rotation.numpy())
  mean_yaw, jac = chart(mean.rotation.numpy())
  yaw_err = wrap(truth_yaw - mean_yaw)
  jacobian = np.zeros((n, 3, 9))
  jacobian[:, :2, 3:6] = mean.rotation.numpy()[:, :2]
  jacobian[:, 2, :3] = jac
  factor = jacobian @ lower
  global_std = np.linalg.norm(factor, axis=2)
  xy = (truth.position - mean.position).numpy()[:, :2]
  scale = np.array([100, 100, 180 / np.pi])
  global_error = np.column_stack((xy, yaw_err))
  use = np.isfinite(yaw_err)
  joint = np.linalg.cholesky((factor[use] @ factor[use].transpose(0, 2, 1)))
  white = np.linalg.solve(joint, global_error[use, :, None])
  root = posterior_values_kernel(belief, truth).numpy().mean(axis=0)
  metrics = dict(
    local_nees_per_dim=local_nees.mean(),
    root_nees_per_dim=root[4] / 9,
    root_nll=root[3],
    root_position_rmse_m=np.sqrt(root[1]),
    root_rotation_rmse_deg=np.sqrt(root[0]),
    root_velocity_rmse_m_s=np.sqrt(root[2]),
    xy_yaw_nees_per_dim=(white**2).sum() / 3 / use.sum() if use.any() else np.nan,
  )
  error = np.column_stack((local_error, global_error * scale))
  std = np.column_stack((local_std, global_std * scale))
  calibration = np.stack([sumstats(e, s) for e, s in zip(error.T, std.T, strict=True)])
  scheduled, usable, fused = data[:-1, 75:78].T.astype(bool)
  if (
    np.any(fused & ~usable)
    or np.any(usable & ~scheduled)
    or (hz == 0 and scheduled.any())
  ):
    raise ValueError("Invalid heading packet masks")
  pre, pre_std, z = data[:-1, 78:81].T
  planar = data.shape[1] >= PLANAR_WIDTH
  legacy_width = PLANAR_WIDTH if planar else HEADING_WIDTH
  if data.shape[1] > legacy_width:
    heading_std = data[:-1, legacy_width][fused]
  nis = wrap(z[fused] - pre[fused]) ** 2 / (pre_std[fused] ** 2 + heading_std**2)
  if not np.isfinite(nis).all():
    raise ValueError("Invalid heading innovation")
  packet = {
    k: int(v.sum())
    for k, v in zip(
      ("scheduled", "usable", "fused"), (scheduled, usable, fused), strict=True
    )
  }
  if planar:
    xy_used = data[:-1, 81].astype(bool)
    if np.any(xy_used & ~scheduled):
      raise ValueError("Unexpected XY correction on an unscheduled frame")
    packet["xy_fused"] = int(xy_used.sum())
    for stage, col in (("before", 82), ("after", 24)):
      difference = data[:-1, col : col + 2][xy_used] - data[:-1, 9:11][xy_used]
      packet[f"xy_{stage}_sse"] = np.square(difference.astype(float)).sum()
  packet["nis_sum"] = nis.sum()
  events = {
    stage: sumstats(np.rad2deg(e[fused]), np.rad2deg(s[fused]))
    for stage, e, s in (
      ("before", wrap(truth_yaw - pre), pre_std),
      ("after", yaw_err, global_std[:, 2]),
    )
  }
  index = np.arange(n)
  last = np.maximum.accumulate(np.where(fused, index, -1))
  age = (index - last) * dt
  bins = np.where(last < 0, -1, np.searchsorted(AGE_EDGES, age, side="right") - 1)
  ages = {
    k: sumstats(error[bins == k, -1], std[bins == k, -1]) for k in np.unique(bins)
  }
  actual = data[:, 9:12].astype(float)
  path_length = np.linalg.norm(np.diff(actual, axis=0)[:, :2], axis=1).sum()
  length3 = np.linalg.norm(np.diff(actual, axis=0), axis=1).sum()
  metrics.update(path_xy_m=path_length, duration_s=n * dt)
  for name, rotation in (
    ("posterior", None),
    ("truth_R", data[:, :9]),
    ("estimated_R", data[:, 15:24]),
  ):
    if rotation is None:
      trajectory = data[:, 24:27].astype(float)
      trajectory = actual[0] + trajectory - trajectory[0]
    else:
      vel = (rotation.reshape(-1, 3, 3).astype(float) @ data[:, 27:30, None])[:, :, 0]
      trajectory = actual[0] + np.vstack(
        (np.zeros(3), np.cumsum((vel[1:] + vel[:-1]) * (dt / 2), axis=0))
      )
    for dim, total in ((2, path_length), (3, length3)):
      scores = distances(trajectory[:, :dim], actual[:, :dim], total)
      for metric, value in zip(("ate_m", "fde_m", "drift_pct"), scores, strict=True):
        metrics[f"{name}_{'xy' if dim == 2 else 'xyz'}_{metric}"] = value
  return metrics, calibration, packet, events, ages


def score_episode(shard, manifest, scenario, planned):
  tracking = read_episode(scenario.path(shard), manifest["identity"], planned)
  if tracking is None:
    raise ValueError(f"Missing or invalid tracking for {scenario}")
  status, frames, _ = tracking
  data, dt = read_states(shard, manifest, scenario, status, frames)
  stats = score(data, dt, manifest["heading_hz"], manifest["heading_std"])
  return scenario, status, len(frames), stats


def build_report(folder):
  torch.set_num_threads(1)
  base = load_manifest(folder)
  if not base.get("root_posterior"):
    raise ValueError("Study has no v8 posterior records")
  weights = bootstrap_weights(base)
  motions = [m["name"] for m in base["motions"]]
  rows = []
  calibration = []
  cal_baseline = {}
  cal_contrasts = []
  packets = []
  ages = []
  events = []
  for hz in base["frequencies"]:
    shard = folder / f"{hz}Hz"
    manifest = load_manifest(shard)
    if manifest["study_identity"] != base["identity"] or manifest["heading_hz"] != hz:
      raise ValueError("Wrong frequency or study")
    for mode, (_, estimator) in manifest["routes"].items():
      if estimator is None:
        continue
      key = dict(
        heading_hz=hz,
        mode=mode,
        training_steps=manifest["checkpoints"][estimator]["collected_steps"],
      )
      sums = np.zeros((len(motions), len(COMP), 7))
      counts = defaultdict(float)
      event_sums = defaultdict(lambda: np.zeros(7))
      age_sums = defaultdict(lambda: np.zeros(7))
      scenarios = [
        Scenario(m["name"], seed, mode)
        for m in manifest["motions"]
        for seed in manifest["seeds"]
      ]
      steps = {m["name"]: m["steps"] for m in manifest["motions"]}
      with ThreadPoolExecutor(max_workers=1 if base["pilot"] else 8) as pool:
        results = pool.map(
          partial(score_episode, shard, manifest),
          scenarios,
          (steps[s.clip] for s in scenarios),
        )
        for scenario, status, n, (metrics, cal, packet, event, age) in results:
          rows.append(
            dict(
              **key,
              clip=scenario.clip,
              seed=scenario.seed,
              status=status,
              frames=n,
              **metrics,
            )
          )
          sums[motions.index(scenario.clip)] += cal
          for k, v in packet.items():
            counts[k] += v
          for k, v in event.items():
            event_sums[k] += v
          for k, v in age.items():
            age_sums[k] += v
      for j, (component, unit) in enumerate(zip(COMP, UNIT, strict=True)):
        draws = weights @ sums[:, j, :]
        point = calibration_row(draws[0])
        row = dict(**key, component=component, unit=unit, **point)
        with np.errstate(divide="ignore", invalid="ignore"):
          scores = dict(
            rmse=np.sqrt(draws[:, 2] / draws[:, 0]),
            coverage1_pct=100 * draws[:, 5] / draws[:, 3],
            coverage2_pct=100 * draws[:, 6] / draws[:, 3],
          )
        for metric, samples in scores.items():
          valid = samples[1:][np.isfinite(samples[1:])]
          row[metric + "_lo"], row[metric + "_hi"] = (
            np.quantile(valid, [0.025, 0.975]) if len(valid) else (None, None)
          )
          index = (mode, component, metric)
          if hz == 0:
            cal_baseline[index] = samples
          elif index in cal_baseline:
            delta = samples - cal_baseline[index]
            valid = delta[1:][np.isfinite(delta[1:])]
            lo, hi = np.quantile(valid, [0.025, 0.975]) if len(valid) else (None, None)
            cal_contrasts.append(
              dict(
                **key,
                component=component,
                metric=metric,
                delta_vs_zero=delta[0],
                lo=lo,
                hi=hi,
              )
            )
        calibration.append(row)
      packets.append(
        dict(
          **key,
          scheduled=int(counts["scheduled"]),
          usable=int(counts["usable"]),
          fused=int(counts["fused"]),
          mean_nis=counts["nis_sum"] / counts["fused"] if counts["fused"] else None,
        )
      )
      if "xy_std" in manifest:
        used = counts["xy_fused"]
        packets[-1]["xy_fused"] = int(used)
        for stage in ("before", "after"):
          packets[-1][f"xy_{stage}_rmse_m"] = (
            np.sqrt(counts[f"xy_{stage}_sse"] / used) if used else None
          )
      for k, v in event_sums.items():
        events.append(dict(**key, stage=k, **calibration_row(v)))
      for k, v in sorted(age_sums.items()):
        label = (
          ("no_heading" if hz == 0 else "before_first") if k < 0 else str(AGE_EDGES[k])
        )
        ages.append(dict(**key, age_bin_start_s=label, **calibration_row(v)))
  summary = []
  paired = []
  baseline = {}
  metrics = list(rows[0])[list(rows[0]).index("frames") + 1 :]
  for hz in base["frequencies"]:
    for mode, (_, estimator) in base["routes"].items():
      if estimator is None:
        continue
      for status in ("all", "success", "failure"):
        chosen = [
          r
          for r in rows
          if r["mode"] == mode
          and r["heading_hz"] == hz
          and (status == "all" or r["status"] == status)
        ]
        if not chosen:
          continue
        ci_key = dict(heading_hz=hz, mode=mode, status=status, episodes=len(chosen))
        for metric in metrics:
          total = np.zeros(len(motions))
          count = total.copy()
          for r in chosen:
            if np.isfinite(r[metric]):
              idx = motions.index(r["clip"])
              total[idx] += r[metric]
              count[idx] += 1
          if not count.sum():
            continue
          den = weights @ count
          samples = np.divide(
            weights @ total, den, out=np.full(len(den), np.nan), where=den > 0
          )
          lo, hi = np.nanquantile(samples[1:], [0.025, 0.975])
          summary.append(dict(**ci_key, metric=metric, value=samples[0], lo=lo, hi=hi))
          if status == "all":
            if hz == 0:
              baseline[mode, metric] = samples
            elif (mode, metric) in baseline:
              diff = samples - baseline[mode, metric]
              lo, hi = np.nanquantile(diff[1:], [0.025, 0.975])
              paired.append(
                dict(**ci_key, metric=metric, delta_vs_zero=diff[0], lo=lo, hi=hi)
              )
  out = folder / "posterior-report"
  out.mkdir(exist_ok=True)
  empty_fields = {
    "paired": (
      "heading_hz",
      "mode",
      "status",
      "episodes",
      "metric",
      "delta_vs_zero",
      "lo",
      "hi",
    ),
    "calibration-paired": (
      "heading_hz",
      "mode",
      "training_steps",
      "component",
      "metric",
      "delta_vs_zero",
      "lo",
      "hi",
    ),
  }
  for name, table in (
    ("episodes", rows),
    ("calibration", calibration),
    ("odometry", summary),
    ("paired", paired),
    ("calibration-paired", cal_contrasts),
    ("packets", packets),
    ("packet-update", events),
    ("packet-age", ages),
  ):
    write_csv(out / f"{name}.csv", table, empty_fields=empty_fields.get(name, ()))
  plot_reports(out, base, calibration, summary, packets, events, ages)
  atomic_json(
    out / "validation.json",
    dict(
      study_identity=base["identity"],
      episodes=len(rows),
      control_frames=sum(r["frames"] for r in rows),
      frequencies=base["frequencies"],
      pilot=base["pilot"],
      age_bin_lower_s=AGE_EDGES[:-1].tolist(),
      terminal="post-action proprioception only",
    ),
  )
  print(f"Posterior report: {len(rows)} episodes in {out}", flush=True)


def plot_reports(out, base, calibration, summary, packets, events, ages):
  modes = [k for k, v in base["routes"].items() if v[1]]
  hz = base["frequencies"]

  def draw(ax, rows, x, y, title, *, dashed=False):
    for mode in modes:
      used = [r for r in rows if r["mode"] == mode]
      ax.plot(
        [r[x] for r in used],
        [r[y] for r in used],
        marker="." if dashed else "o",
        linestyle="--" if dashed else "-",
        color=f"C{modes.index(mode)}",
        label="_nolegend_" if dashed else mode,
      )
      if used and y + "_lo" in used[0]:
        ax.fill_between(
          [r[x] for r in used],
          np.asarray([r[y + "_lo"] for r in used], float),
          np.asarray([r[y + "_hi"] for r in used], float),
          color=f"C{modes.index(mode)}",
          alpha=0.08,
        )
    ax.set_title(title)
    ax.grid(alpha=0.2)
    if x == "heading_hz":
      ax.set(
        xticks=hz,
        xlabel="Localization frequency (Hz)"
        if "xy_std" in base
        else "Heading frequency (Hz)",
      )

      frequency_ticks(ax, hz)
    elif x == "age":
      ax.set_xlim(left=0)
    if not y.startswith("coverage"):
      # draw() may overlay predicted sigma on a previously drawn error curve.
      ax.set_yscale("linear")
      error_scale(ax)

  for name, components in (("observable", COMP[:6]), ("xy-yaw", COMP[6:])):
    fig = figure((3.2 * len(components), 8))
    for component, axes in zip(
      components, fig.subplots(3, len(components)).T, strict=True
    ):
      used = [r for r in calibration if r["component"] == component]
      draw(
        axes[0],
        used,
        "heading_hz",
        "rmse",
        component + " RMSE (" + used[0]["unit"] + ")",
      )
      draw(
        axes[0],
        used,
        "heading_hz",
        "mean_sigma",
        f"{component} RMSE / mean σ ({used[0]['unit']})",
        dashed=True,
      )
      for ax, key, target in zip(
        axes[1:], ("coverage1_pct", "coverage2_pct"), (68.27, 95.45), strict=True
      ):
        draw(ax, used, "heading_hz", key, component + f" {key[8]}σ coverage (%)")
        ax.axhline(target, ls="--", lw=1, color="black")
        ax.set_ylim(0, 103)
    fig.legend(
      *fig.axes[0].get_legend_handles_labels(),
      loc="outside upper center",
      ncols=len(modes),
    )
    fig.supxlabel(
      "Solid: RMSE     Dashed: mean predicted σ (top), Gaussian coverage target (below)",
      fontsize=10,
    )
    finish(fig, out / f"calibration-{name}.png")
  fig = figure((15, 7))
  for ax, metric in zip(
    fig.subplots(2, 3).flat,
    (
      "posterior_xy_ate_m",
      "posterior_xy_fde_m",
      "posterior_xy_drift_pct",
      "truth_R_xy_ate_m",
      "estimated_R_xy_ate_m",
      "root_velocity_rmse_m_s",
    ),
    strict=True,
  ):
    draw(
      ax,
      [r for r in summary if r["metric"] == metric and r["status"] == "all"],
      "heading_hz",
      "value",
      metric,
    )
  fig.legend(
    *fig.axes[0].get_legend_handles_labels(),
    loc="outside upper center",
    ncols=len(modes),
  )
  finish(fig, out / "odometry.png")
  positive = [rate for rate in hz if rate > 0]
  nrows = 1 + 2 * ((len(positive) + 2) // 3)
  fig = figure((14, 3.5 * nrows))
  axs = fig.subplots(nrows, 3, squeeze=False)
  for ax in axs[1:].flat:
    ax.set_visible(False)
  for ax, stage in zip(axs[0, :2], ("before", "after"), strict=True):
    used = [r for r in events if r["stage"] == stage]
    draw(ax, used, "heading_hz", "rmse", stage + " fusion yaw RMSE (deg)")
    draw(
      ax,
      used,
      "heading_hz",
      "mean_sigma",
      stage + " fusion yaw RMSE / σ (deg)",
      dashed=True,
    )
  draw(axs[0, 2], packets, "heading_hz", "mean_nis", "Heading innovation NIS")
  axs[0, 2].axhline(1, color="black", ls="--")
  for index, h in enumerate(positive):
    row, col = divmod(index, 3)
    ax, coverage_ax = axs[1 + 2 * row : 3 + 2 * row, col]
    ax.set_visible(True)
    coverage_ax.set_visible(True)
    used = [
      dict(r, age=float(r["age_bin_start_s"]))
      for r in ages
      if r["heading_hz"] == h and r["age_bin_start_s"] != "before_first"
    ]
    draw(ax, used, "age", "rmse", f"{h:g} Hz: yaw RMSE (deg)")
    ax.set_xlabel("Time since fusion, bin lower edge (s)")
    draw(coverage_ax, used, "age", "coverage2_pct", f"{h:g} Hz: yaw 2σ coverage (%)")
    coverage_ax.axhline(95.45, ls="--", color="black", lw=1)
    coverage_ax.set(xlabel="Time since fusion, bin lower edge (s)", ylim=(0, 103))
  fig.legend(
    *fig.axes[0].get_legend_handles_labels(),
    loc="outside upper center",
    ncols=len(modes),
  )
  finish(fig, out / "heading-updates.png")
