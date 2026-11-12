"""Damped-least-squares (Levenberg-Marquardt) IK for a single G1 arm.

Copied from humanoid-arm-sim/arm_ik.py (same project family, vendored here so
hand_policy stays self-contained per its own convention -- see sim/g1_scene_
builder.py's module docstring) -- unmodified otherwise. Solves for the joint
angles of a named chain of hinge joints that bring a point rigidly attached
to a body to a target world position/orientation; G1's arm is 7-DOF for a 6D
target, so the extra DOF is resolved with a nullspace bias back toward a home
posture rather than left undetermined.
"""

from __future__ import annotations

import numpy as np
import mujoco


def _orientation_error(target_quat: np.ndarray, current_quat: np.ndarray) -> np.ndarray:
    """Small-angle axis-angle error rotating current_quat onto target_quat."""
    neg = np.empty(4)
    mujoco.mju_negQuat(neg, current_quat)
    err_quat = np.empty(4)
    mujoco.mju_mulQuat(err_quat, target_quat, neg)
    if err_quat[0] < 0:
        err_quat = -err_quat
    return 2.0 * err_quat[1:4]


class ArmIK:
    """IK solver bound to one arm's joint chain (e.g. the 7 right_* arm joints)."""

    def __init__(
        self,
        model: mujoco.MjModel,
        joint_names: list[str],
        body_name: str,
        local_point: tuple[float, float, float] = (0.0, 0.0, 0.0),
        home_qpos: np.ndarray | None = None,
    ):
        self.model = model
        self.body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, body_name)
        if self.body_id < 0:
            raise ValueError(f"Unknown body '{body_name}'")

        joint_ids = []
        for name in joint_names:
            jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)
            if jid < 0:
                raise ValueError(f"Unknown joint '{name}'")
            joint_ids.append(jid)

        self.qpos_adr = np.array([model.jnt_qposadr[j] for j in joint_ids])
        self.dof_adr = np.array([model.jnt_dofadr[j] for j in joint_ids])
        self.jnt_range = np.array([model.jnt_range[j] for j in joint_ids])
        self.local_point = np.array(local_point, dtype=np.float64)
        self.ndof = len(joint_ids)
        self.home_qpos = (
            np.array(home_qpos, dtype=np.float64)
            if home_qpos is not None
            else np.mean(self.jnt_range, axis=1)
        )

        self._jacp = np.zeros((3, model.nv))
        self._jacr = np.zeros((3, model.nv))

    def current_qpos(self, data: mujoco.MjData) -> np.ndarray:
        return data.qpos[self.qpos_adr].copy()

    def ee_pose(self, data: mujoco.MjData) -> tuple[np.ndarray, np.ndarray]:
        """World-space (position, quaternion) of the tracked point/body."""
        xpos = data.xpos[self.body_id]
        xmat = data.xmat[self.body_id].reshape(3, 3)
        point = xpos + xmat @ self.local_point
        quat = np.empty(4)
        mujoco.mju_mat2Quat(quat, data.xmat[self.body_id])
        return point, quat

    def solve(
        self,
        data: mujoco.MjData,
        target_pos: np.ndarray,
        target_quat: np.ndarray | None = None,
        max_iters: int = 150,
        tol: float = 1e-5,
        damping: float = 1e-4,
        step_clamp: float = 0.3,
        nullspace_gain: float = 0.1,
    ) -> np.ndarray:
        """Mutates data.qpos in place for this arm's joints; returns the result.

        Other joints (legs, waist, other arm) are left untouched -- caller is
        responsible for calling mj_kinematics/mj_forward before reading results
        elsewhere, and for holding the rest of the body still (e.g. the fixed
        pelvis g1_scene_builder.build_scene already sets up).
        """
        for _ in range(max_iters):
            mujoco.mj_kinematics(self.model, data)
            mujoco.mj_comPos(self.model, data)  # mj_jac silently returns all-zero without this

            point, quat = self.ee_pose(data)
            mujoco.mj_jac(self.model, data, self._jacp, self._jacr, point, self.body_id)
            Jp = self._jacp[:, self.dof_adr]

            pos_err = target_pos - point
            if target_quat is not None:
                rot_err = _orientation_error(target_quat, quat)
                Jr = self._jacr[:, self.dof_adr]
                err = np.concatenate([pos_err, rot_err])
                J = np.vstack([Jp, Jr])
            else:
                err = pos_err
                J = Jp

            if np.linalg.norm(err) < tol:
                break

            JJt = J @ J.T + damping * np.eye(J.shape[0])
            dq = J.T @ np.linalg.solve(JJt, err)

            # Nullspace bias toward home posture, projected off the task Jacobian.
            null_proj = np.eye(self.ndof) - J.T @ np.linalg.solve(JJt, J)
            q_now = data.qpos[self.qpos_adr]
            dq += nullspace_gain * (null_proj @ (self.home_qpos - q_now))

            dq = np.clip(dq, -step_clamp, step_clamp)
            q_new = np.clip(q_now + dq, self.jnt_range[:, 0], self.jnt_range[:, 1])
            data.qpos[self.qpos_adr] = q_new

        # Leave data's kinematics consistent with the qpos we're returning, so a
        # caller reading ee_pose()/xpos right after solve() sees the final pose.
        mujoco.mj_kinematics(self.model, data)
        mujoco.mj_comPos(self.model, data)
        return data.qpos[self.qpos_adr].copy()
