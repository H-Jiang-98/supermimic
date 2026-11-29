"""Frozen manifests, resumable batches and joint tracking/odometry evaluation."""

from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path

import numpy as np

from supermimic.validation.config import (
  CONFIG_GROUPS,
  LOCAL_STUDY_VERSION,
  LOCAL_VARIANTS,
  VARIANTS,
  atomic_json,
  digest,
  file_digest,
)

VERSION = "eit_joint_multiclip_v5"


def simulation_protocol(manifest):
  # Plot settings and CLI scheduling may change between runs. Keep the original
  # manifest and identity on disk so existing per-method task keys stay valid.
  presentation = CONFIG_GROUPS["plots"] | CONFIG_GROUPS["viewer"] | {"methods"}
  orchestration = {
    "validation/report.py",
    "validation/viewer.py",
    "validation/study.py",
  }
  return {
    **{k: v for k, v in manifest.items() if k != "identity"},
    "config": {k: v for k, v in manifest["config"].items() if k not in presentation},
    "source_sha256": {
      k: v for k, v in manifest["source_sha256"].items() if k not in orchestration
    },
  }


def resume_manifest(frozen, current):
  if frozen["identity"] != digest({k: v for k, v in frozen.items() if k != "identity"}):
    raise ValueError("Frozen manifest checksum mismatch")
  if simulation_protocol(frozen) != simulation_protocol(current):
    raise ValueError("Frozen simulation protocol differs; use a new output directory")
  return frozen


def tasks(manifest, variants=None):
  cfg = manifest["config"]
  if variants is None:
    variants = (
      ["C-posterior"]
      if manifest["kind"] == "odometry"
      else (
        LOCAL_VARIANTS if manifest.get("version") == LOCAL_STUDY_VERSION else VARIANTS
      )
    )
  for motion in manifest["motions"]:
    for variant in variants:
      for start in range(0, cfg["num_domain_contexts"], cfg["num_envs"]):
        ids = list(
          range(start, min(start + cfg["num_envs"], cfg["num_domain_contexts"]))
        )
        key = digest([manifest["identity"], motion["sha256"], variant, ids])[:24]
        yield key, motion, variant, ids


def load_task(output, key, manifest, fields=None):
  meta_path = output / "tasks" / f"{key}.json"
  arrays_path = meta_path.with_suffix(".npz")
  if not meta_path.exists() or not arrays_path.exists():
    return None
  try:
    meta = json.loads(meta_path.read_text())
    if meta["identity"] != manifest["identity"] or meta["array_sha256"] != file_digest(
      arrays_path
    ):
      return None
    with np.load(arrays_path, allow_pickle=False) as data:
      arrays = {k: data[k] for k in (data.files if fields is None else fields)}
    return meta, arrays
  except (ValueError, KeyError, OSError):
    return None


def save_task(output, key, arrays, metadata):
  path = output / "tasks" / f"{key}.npz"
  path.parent.mkdir(parents=True, exist_ok=True)
  with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as stream:
    tmp = Path(stream.name)
    try:
      np.savez_compressed(stream, **arrays)
      stream.flush()
      os.fsync(stream.fileno())
      tmp.replace(path)
    finally:
      tmp.unlink(missing_ok=True)
  atomic_json(
    path.with_suffix(".json"), {**metadata, "array_sha256": file_digest(path)}
  )
