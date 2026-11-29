"""Run tracking evaluation batches with paired motion and noise."""

# PyTorch 2.14 dynamically re-exports public tensor factories and operations.
# pyright: reportPrivateImportUsage=false

import json
from collections import Counter
from time import perf_counter
from zipfile import BadZipFile

from supermimic.validation.config import atomic_json
from supermimic.validation.nominal import (
  atomic_npz,
  batches,
  read_controls,
  read_episode,
  save_episode,
  scenario_groups,
  tracking_digest,
)


def episode_ready(output, manifest, scenario, planned, record, audit):
  from supermimic.validation.nominal_posterior import MODE, load_posterior

  track = read_episode(
    scenario.path(output),
    manifest["identity"],
    planned,
    packet_std_fields=manifest.get("packet_std_fields", ()),
  )
  if track is None:
    return False
  if audit:
    try:
      path = scenario.path(output / "controls")
      read_controls(path, track[1])
      if "heading_hz" in manifest:
        import numpy as np

        with np.load(path, allow_pickle=False) as data:
          masks = ("heading_applied",)
          if "xy_std" in manifest:
            masks += ("xy_applied", "xy_available", "heading_available")
          if any(
            key not in data
            or data[key].dtype != np.bool_
            or data[key].shape != (len(track[1]),)
            for key in masks
          ):
            return False
    except ValueError:
      return False
  if manifest.get("root_posterior") and manifest["routes"][scenario.mode][1]:
    from supermimic.validation.posterior_v8 import read_states

    try:
      read_states(output, manifest, scenario, track[0], track[1])
    except (ValueError, OSError, KeyError, EOFError, BadZipFile):
      return False
  if record and scenario.mode == MODE:
    try:
      load_posterior(output, manifest, scenario, track[0], track[1])
    except ValueError:
      return False
  return True


def run(args, paths, manifest, saved, device, capacity, output):
  import torch

  from supermimic.validation.tracking_v8 import TrackingV8Runtime

  plan = {m["name"]: m["steps"] for m in manifest["motions"]}
  full = list(batches(list(scenario_groups(manifest)), capacity, args.layout))
  slots = max(map(len, full))
  layout = dict(layout=args.layout, capacity=capacity, allocated_slots=slots)
  layout_path = output / "layout.json"
  for path in (layout_path, output / "timing.json"):
    if path.exists():
      prior = json.loads(path.read_text())
      if any(prior[k] != v for k, v in layout.items()):
        raise ValueError(f"Resume requires the original layout {path}")
  atomic_json(layout_path, layout)
  timing_path = output / "timing.json"
  old_timings = (
    json.loads(timing_path.read_text())["batches"] if timing_path.exists() else []
  )
  timings = {b.get("batch_index", i): b for i, b in enumerate(old_timings, 1)}
  queue = [
    (i, batch)
    for i, batch in enumerate(full, 1)
    if (output / f".batch-{i}.pending").exists()
    or i not in timings
    or not all(
      episode_ready(
        output,
        manifest,
        s,
        plan[s.clip],
        args.record_belief_posterior,
        args.audit_controls,
      )
      for s in batch
    )
  ]
  if not queue:
    return
  torch.set_num_threads(1)
  if device.startswith("cuda"):
    torch.cuda.set_device(device)
    torch.cuda.reset_peak_memory_stats(device)
  started = perf_counter()
  # MuJoCo pools contact candidates across worlds. Different seeds of a
  # single clip can hit the floor together, particularly in sequential runs.
  largest_cohort = max(max(Counter(s.clip for s in batch).values()) for batch in full)
  runtime = TrackingV8Runtime(
    paths, manifest, saved, device, slots, largest_cohort, not args.no_compile
  )
  initialization = perf_counter() - started

  audit_digests = {}

  def persist(scenario, status, planned, frames, terms, **packet_stds):
    if args.audit_controls:
      audit_digests[scenario] = tracking_digest(frames)
    save_episode(
      scenario.path(output),
      manifest["identity"],
      status,
      planned,
      frames,
      terms,
      **packet_stds,
    )

  def persist_posterior(scenario, status, frames, dt, fields):
    from supermimic.validation.nominal_posterior import save_posterior

    save_posterior(output, manifest, scenario, status, frames, dt, fields)

  def audit(scenario, actions, noise, **extras):
    atomic_npz(
      scenario.path(output / "controls"),
      **extras,
      actions=actions,
      noise=noise,
      tracking_sha256=audit_digests.pop(scenario),
    )

  try:
    for i, batch in queue:
      # Old, individually valid files can survive a crash during a batch repair.
      # Mark the batch complete once all files and timing have been replaced.
      pending = output / f".batch-{i}.pending"
      pending.touch()
      started = perf_counter()
      warm = runtime.warmup_s
      steps, errors, write_s = runtime.run(
        batch,
        persist,
        persist_posterior if args.record_belief_posterior else None,
        audit if args.audit_controls else None,
        **({"posterior_output": output} if manifest.get("root_posterior") else {}),
      )
      elapsed = perf_counter() - started
      warm = runtime.warmup_s - warm
      timings[i] = dict(
        batch_index=i,
        episodes=len(batch),
        effective_steps=steps,
        elapsed_s=elapsed,
        filter_warmup_s=warm,
        write_s=write_s,
      )
      print(
        f"batch {i}/{len(full)}: {len(batch)} episodes, {steps} steps in {elapsed:.2f}s (filter warmup {warm:.2f}s)",
        flush=True,
      )
      atomic_json(
        output / "timing.json",
        dict(
          layout=args.layout,
          capacity=capacity,
          allocated_slots=slots,
          nconmax=runtime.raw.cfg.sim.nconmax,
          dt=getattr(runtime.raw, "step_dt", None),
          initialization_s=initialization,
          batches=[timings[j] for j in sorted(timings)],
          peak_cuda_bytes=torch.cuda.max_memory_allocated(device)
          if device.startswith("cuda")
          else 0,
          steady_steps_s=sum(b["effective_steps"] for b in timings.values())
          / sum(
            b["elapsed_s"] - b["filter_warmup_s"] - b["write_s"]
            for b in timings.values()
          ),
        ),
      )
      pending.unlink()
      if errors:
        raise RuntimeError(
          f"Nonfinite evaluation state in {errors}; inspect invalid episode artifacts"
        )
  finally:
    runtime.close()
