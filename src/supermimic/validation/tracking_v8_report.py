"""Rebuild all v8 tracking tables and frequency curves from scored episodes."""

import json
from pathlib import Path

import numpy as np

from supermimic.validation.config import atomic_json
from supermimic.validation.nominal import FRAME_COLUMNS
from supermimic.validation.nominal_plots import axes_style, figure, finish
from supermimic.validation.nominal_report import (
  bootstrap_weights,
  estimates,
  interval,
  load_manifest,
  load_tracking,
  write_csv,
)


def verify_pilot(directory, manifest, records, paired_noise):
  from supermimic.validation.nominal import Scenario
  from supermimic.validation.tracking_v8 import HeadingObservations

  motions = {m["name"]: m for m in manifest["motions"]}
  dt = json.loads((directory / "timing.json").read_text())["dt"]
  packet_count = 0
  for r in records:
    scenario = Scenario(r["clip"], r["seed"], r["mode"])
    motion = motions[scenario.clip]
    n = r["executed"]
    schedule = HeadingObservations(
      [(motion["sha256"], scenario.seed)], n, manifest["heading_hz"], dt, "cpu"
    )
    expected = schedule.valid[:, 0].numpy()
    if scenario.mode == "GT":
      expected = np.zeros(n, dtype=bool)
    with np.load(scenario.path(directory / "controls"), allow_pickle=False) as audit:
      np.testing.assert_array_equal(audit["heading_applied"], expected)
      noise = audit["noise"]
      other = paired_noise.get((scenario.clip, scenario.seed), noise)
      shared = min(n, len(other))
      np.testing.assert_array_equal(other[:shared], noise[:shared])
      paired_noise[scenario.clip, scenario.seed] = noise if n >= len(other) else other
      if not np.isfinite(audit["actions"]).all():
        raise ValueError(f"Invalid pilot actions in {scenario}")
    packet_count += int(expected.sum())
  return packet_count


def frequency_report(folder):
  folder = Path(folder)
  base = load_manifest(folder)
  freqs = base["frequencies"]
  weights = bootstrap_weights(base)
  rows, episodes, paired = [], [], []
  baseline = {}
  packet_counts, paired_noise = {}, {}
  for hz in freqs:
    directory = folder / f"{hz:g}Hz"
    manifest = load_manifest(directory)
    if manifest["study_identity"] != base["identity"] or manifest["heading_hz"] != hz:
      raise ValueError(f"Wrong heading condition in {directory}")
    data, records = load_tracking(directory, manifest)
    if base["pilot"]:
      packet_counts[str(hz)] = verify_pilot(directory, manifest, records, paired_noise)
    episodes.extend(dict(heading_hz=hz, **r) for r in records)
    stats = {
      mode: estimates(list(group.values()), weights) for mode, group in data.items()
    }
    if hz == 0:
      baseline = stats
    else:
      stats["GT"] = baseline["GT"]
    for mode, metrics in stats.items():
      row = dict(
        heading_hz=hz,
        mode=mode,
        scenarios=len(base["motions"]) * len(base["seeds"]),
        trajectory_source_hz=0 if mode == "GT" else hz,
      )
      for key, samples in metrics.items():
        ci = interval(samples)
        row[key] = ci["value"]
        row[key + "_lo"], row[key + "_hi"] = ci["ci95"]
      rows.append(row)
    contrasts = [
      ("GT-Estimated minus GT", stats["GT-Estimated"], stats["GT"]),
      ("Mean minus GT-Estimated", stats["Mean-in-Loop"], stats["GT-Estimated"]),
      ("Belief minus Mean", stats["Belief-in-Loop"], stats["Mean-in-Loop"]),
    ]
    if hz:
      contrasts.extend(
        (mode + " minus 0 Hz", values, baseline[mode])
        for mode, values in stats.items()
        if mode != "GT"
      )
    for name, a, b in contrasts:
      for metric in a:
        ci = interval(a[metric] - b[metric])
        paired.append(
          dict(
            heading_hz=hz,
            contrast=name,
            metric=metric,
            value=ci["value"],
            lo=ci["ci95"][0],
            hi=ci["ci95"][1],
          )
        )
    del data
  write_csv(folder / "tracking.csv", rows)
  write_csv(folder / "episodes.csv", episodes)
  write_csv(folder / "paired.csv", paired)
  atomic_json(
    folder / "report.json",
    dict(
      study_identity=base["identity"],
      pilot=base["pilot"],
      applied_pilot_packets=packet_counts,
      unique_episodes=len(episodes),
      tracking=rows,
    ),
  )
  fig = figure((13, 7))
  for ax, column, title in zip(
    fig.subplots(2, 3).flat,
    FRAME_COLUMNS[:-1],
    (
      "Local MPJPE (cm)",
      "Height error (cm)",
      "Roll error (°)",
      "Pitch error (°)",
      "Body velocity error (m/s)",
      "Global root position error (cm)",
    ),
    strict=True,
  ):
    for mode in base["routes"]:
      values = [r for r in rows if r["mode"] == mode]
      k = column + "_mean"
      (line,) = ax.plot(freqs, [r[k] for r in values], marker="o", label=mode)
      ax.fill_between(
        freqs,
        [r[k + "_lo"] for r in values],
        [r[k + "_hi"] for r in values],
        alpha=0.1,
        color=line.get_color(),
      )
    ax.set(title=title, xticks=freqs, xlabel="Heading frequency (Hz)")
    axes_style(ax, "y")
  fig.axes[0].legend(fontsize=8)
  finish(fig, folder / "tracking-by-frequency.png")
  print(f"{len(episodes)} unique episodes: {folder / 'tracking.csv'}", flush=True)
