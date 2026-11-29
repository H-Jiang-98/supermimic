"""Gaussian-kernel tracking reward on world-frame bodies.

Mirrors ``mjlab.tasks.tracking.tracking_env_cfg.rewards``: each tracking term is
``weight * exp(-err_sq / std**2)``, plus the action-rate and joint-limit
penalties. Body poses follow the predicted root xy and yaw. Reference body
linear and angular velocities rotate by the same relative yaw.
"""

from __future__ import annotations

import torch
from mjlab.utils.lab_api.math import matrix_from_quat, quat_inv, quat_mul, yaw_quat

from supermimic.reward_config import DEFAULT_TRACKING_REWARD, TrackingRewardCfg
from supermimic.utils.helpers import rotation_error_magnitude, small_matmul


def body_heading_rotation(
  robot_quat: torch.Tensor, anchor_quat: torch.Tensor
) -> torch.Tensor:
  """World-frame yaw of the robot relative to the reference, shared by all bodies."""
  return matrix_from_quat(
    yaw_quat(quat_mul(robot_quat, quat_inv(anchor_quat)))
  ).unsqueeze(-3)


def rotate_body_vectors(rotation: torch.Tensor, vectors: torch.Tensor) -> torch.Tensor:
  return small_matmul(rotation, vectors.unsqueeze(-1)).squeeze(-1)


def _reanchor_targets(
  target_pos: torch.Tensor,
  target_quat: torch.Tensor,
  pred_root_pos: torch.Tensor,
  pred_root_quat: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
  """Re-anchor target body poses to predicted root xy + yaw.

  Target bodies are expressed in a frame whose xy + yaw come from the
  predicted root and whose z + roll/pitch come from the target root.
  """
  anchor_pos = target_pos[..., 0:1, :]

  delta_pos = torch.cat([pred_root_pos[..., :2], target_pos[..., 0, 2:3]], dim=-1)
  delta_mat = body_heading_rotation(pred_root_quat, target_quat[..., 0, :])

  rel_pos = target_pos - anchor_pos
  tgt_pos = delta_pos.unsqueeze(-2) + rotate_body_vectors(delta_mat, rel_pos)
  tgt_mat = small_matmul(delta_mat, matrix_from_quat(target_quat))
  return tgt_pos, tgt_mat, delta_mat


def tracking_reward(
  aux_state: torch.Tensor,
  pred_pos: torch.Tensor,
  pred_rot_mat: torch.Tensor,
  pred_lin_vel: torch.Tensor,
  pred_ang_vel: torch.Tensor,
  joint_state: torch.Tensor,
  action: torch.Tensor,
  last_action: torch.Tensor,
  target_pos: torch.Tensor,
  target_quat: torch.Tensor,
  target_lin_vel: torch.Tensor,
  target_ang_vel: torch.Tensor,
  soft_joint_pos_limits: torch.Tensor,
  dt: float,
  cfg: TrackingRewardCfg = DEFAULT_TRACKING_REWARD,
) -> torch.Tensor:
  """Gaussian-kernel reward matching the motion-tracking env.

  ``pred_*`` are the predicted bodies in the world frame and ``aux_state`` the
  predicted root pose the targets are re-anchored to.
  """
  tgt_pos, tgt_mat, heading = _reanchor_targets(
    target_pos, target_quat, aux_state[..., :3], aux_state[..., 3:7]
  )
  if cfg.reward_version == "v2":
    target_lin_vel = rotate_body_vectors(heading, target_lin_vel)
    target_ang_vel = rotate_body_vectors(heading, target_ang_vel)

  terms: list[tuple[torch.Tensor, float, float]] = [
    (
      torch.sum((pred_pos[..., 0, :] - target_pos[..., 0, :]) ** 2, dim=-1),
      cfg.motion_global_root_pos,
      cfg.std.motion_global_root_pos,
    ),
    (
      rotation_error_magnitude(
        pred_rot_mat[..., 0, :, :], matrix_from_quat(target_quat[..., 0, :])
      )
      ** 2,
      cfg.motion_global_root_ori,
      cfg.std.motion_global_root_ori,
    ),
    (
      torch.sum((pred_pos - tgt_pos) ** 2, dim=-1).mean(-1),
      cfg.motion_body_pos,
      cfg.std.motion_body_pos,
    ),
    (
      (rotation_error_magnitude(pred_rot_mat, tgt_mat) ** 2).mean(-1),
      cfg.motion_body_ori,
      cfg.std.motion_body_ori,
    ),
    (
      torch.sum((pred_lin_vel - target_lin_vel) ** 2, dim=-1).mean(-1),
      cfg.motion_body_lin_vel,
      cfg.std.motion_body_lin_vel,
    ),
    (
      torch.sum((pred_ang_vel - target_ang_vel) ** 2, dim=-1).mean(-1),
      cfg.motion_body_ang_vel,
      cfg.std.motion_body_ang_vel,
    ),
  ]
  reward = sum(w * torch.exp(-err / std**2) for err, w, std in terms)
  action_rate = torch.sum((action - last_action) ** 2, dim=-1)
  joint_pos, _ = joint_state.chunk(2, dim=-1)
  lo, hi = soft_joint_pos_limits.unbind(-1)
  joint_limit = ((lo - joint_pos).clamp(min=0) + (joint_pos - hi).clamp(min=0)).sum(-1)
  return dt * (
    reward + cfg.action_rate_l2 * action_rate + cfg.joint_limit * joint_limit
  )
