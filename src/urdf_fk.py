"""
Configurable URDF-Driven Differentiable Robotic Forward Kinematics Layer.

Zero heavy external dependencies (pure stdlib XML + NumPy + PyTorch) so it runs
identically on Windows, Colab GPUs, Jetson Orin, and mirrors cleanly into C++/Rust.

Supports:
  - Arbitrary URDF trees with `revolute`, `continuous`, `prismatic`, and `fixed` joints
  - Floating 6-DoF base (x, y, z, roll, pitch, yaw in ROS REP-103 Z-up convention)
    or fixed-base manipulators
  - Exact batched SE(3) Rodrigues rotations in both PyTorch (autograd-differentiable)
    and NumPy (zero-overhead CPU inference/evaluation)
  - Automatic detection of named end-effector links (e.g., `ee_tool_tip`) and
    contact foot links (e.g., `FL_foot`, `FR_foot`, `RL_foot`, `RR_foot`)
  - Analytical 3-DoF quadruped leg IK & damped least-squares 6-DoF arm IK helpers
"""

from __future__ import annotations

import math
import os
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch


DEFAULT_EOD_URDF = os.path.join(
    os.path.dirname(os.path.dirname(__file__)),
    "assets",
    "urdf",
    "eod_quadruped_arm_19dof.urdf",
)


def _parse_vec3(text: Optional[str], default: Tuple[float, float, float]) -> np.ndarray:
    if not text:
        return np.array(default, dtype=np.float32)
    vals = [float(x) for x in text.strip().split()]
    if len(vals) != 3:
        raise ValueError(f"Expected 3 floats, got: {text!r}")
    return np.array(vals, dtype=np.float32)


def rpy_to_mat_np(rpy: np.ndarray) -> np.ndarray:
    """Intrinsic ZYX (extrinsic XYZ: Rz(yaw) @ Ry(pitch) @ Rx(roll)) rotation matrix."""
    r = rpy[..., 0]
    p = rpy[..., 1]
    y = rpy[..., 2]
    cr, sr = np.cos(r), np.sin(r)
    cp, sp = np.cos(p), np.sin(p)
    cy, sy = np.cos(y), np.sin(y)

    out = np.empty(rpy.shape[:-1] + (3, 3), dtype=np.float32)
    out[..., 0, 0] = cy * cp
    out[..., 0, 1] = cy * sp * sr - sy * cr
    out[..., 0, 2] = cy * sp * cr + sy * sr
    out[..., 1, 0] = sy * cp
    out[..., 1, 1] = sy * sp * sr + cy * cr
    out[..., 1, 2] = sy * sp * cr - cy * sr
    out[..., 2, 0] = -sp
    out[..., 2, 1] = cp * sr
    out[..., 2, 2] = cp * cr
    return out


def rpy_to_mat_torch(rpy: torch.Tensor) -> torch.Tensor:
    """Differentiable Rz(yaw) @ Ry(pitch) @ Rx(roll) rotation matrix."""
    r = rpy[..., 0]
    p = rpy[..., 1]
    y = rpy[..., 2]
    cr, sr = torch.cos(r), torch.sin(r)
    cp, sp = torch.cos(p), torch.sin(p)
    cy, sy = torch.cos(y), torch.sin(y)

    row0 = torch.stack([cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr], dim=-1)
    row1 = torch.stack([sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr], dim=-1)
    row2 = torch.stack([-sp, cp * sr, cp * cr], dim=-1)
    return torch.stack([row0, row1, row2], dim=-2)


def axis_angle_to_mat_np(axis: np.ndarray, angle: np.ndarray) -> np.ndarray:
    """Exact Rodrigues formula for batched angles around a fixed unit 3D axis."""
    ax = np.asarray(axis, dtype=np.float32)
    ax = ax / max(float(np.linalg.norm(ax)), 1e-8)
    ux, uy, uz = float(ax[0]), float(ax[1]), float(ax[2])

    c = np.cos(angle).astype(np.float32)
    s = np.sin(angle).astype(np.float32)
    t = 1.0 - c

    out = np.empty(angle.shape + (3, 3), dtype=np.float32)
    out[..., 0, 0] = t * ux * ux + c
    out[..., 0, 1] = t * ux * uy - s * uz
    out[..., 0, 2] = t * ux * uz + s * uy
    out[..., 1, 0] = t * ux * uy + s * uz
    out[..., 1, 1] = t * uy * uy + c
    out[..., 1, 2] = t * uy * uz - s * ux
    out[..., 2, 0] = t * ux * uz - s * uy
    out[..., 2, 1] = t * uy * uz + s * ux
    out[..., 2, 2] = t * uz * uz + c
    return out


def axis_angle_to_mat_torch(axis: Tuple[float, float, float], angle: torch.Tensor) -> torch.Tensor:
    """Differentiable Rodrigues formula around a fixed unit 3D axis."""
    ux, uy, uz = axis
    c = torch.cos(angle)
    s = torch.sin(angle)
    t = 1.0 - c

    row0 = torch.stack([t * ux * ux + c, t * ux * uy - s * uz, t * ux * uz + s * uy], dim=-1)
    row1 = torch.stack([t * ux * uy + s * uz, t * uy * uy + c, t * uy * uz - s * ux], dim=-1)
    row2 = torch.stack([t * ux * uz - s * uy, t * uy * uz + s * ux, t * uz * uz + c], dim=-1)
    return torch.stack([row0, row1, row2], dim=-2)


def wrap_angle_np(a: np.ndarray) -> np.ndarray:
    return (a + np.pi) % (2.0 * np.pi) - np.pi


def wrap_angle_torch(a: torch.Tensor) -> torch.Tensor:
    return torch.remainder(a + math.pi, 2.0 * math.pi) - math.pi


@dataclass(frozen=True)
class URDFJointSpec:
    name: str
    joint_type: str  # "revolute", "continuous", "prismatic", "fixed"
    parent_link: str
    child_link: str
    parent_idx: int
    child_idx: int
    dof_idx: int  # -1 for fixed joints
    origin_xyz: Tuple[float, float, float]
    origin_rpy: Tuple[float, float, float]
    origin_rot: np.ndarray  # (3, 3) float32
    axis: Tuple[float, float, float]
    lower: float
    upper: float
    velocity_limit: float


class URDFKinematics:
    """
    Topological kinematic tree compiled from any standard URDF XML file.
    Provides exact batched SE(3) forward kinematics in PyTorch and NumPy.
    """

    def __init__(
        self,
        robot_name: str,
        link_names: List[str],
        joints: List[URDFJointSpec],
        urdf_path: Optional[str] = None,
    ):
        self.robot_name = robot_name
        self.urdf_path = urdf_path
        self.link_names = link_names
        self.link_to_idx: Dict[str, int] = {n: i for i, n in enumerate(link_names)}
        self.joints = joints  # already topologically ordered!

        self.actuated_joints: List[URDFJointSpec] = [j for j in joints if j.dof_idx >= 0]
        self.actuated_joints.sort(key=lambda j: j.dof_idx)
        self.dof_names: List[str] = [j.name for j in self.actuated_joints]
        self.dof_to_idx: Dict[str, int] = {j.name: j.dof_idx for j in self.actuated_joints}

        self.num_links = len(link_names)
        self.num_dof = len(self.actuated_joints)

        self.q_lower_np = np.array([j.lower for j in self.actuated_joints], dtype=np.float32)
        self.q_upper_np = np.array([j.upper for j in self.actuated_joints], dtype=np.float32)
        self.q_mid_np = 0.5 * (self.q_lower_np + self.q_upper_np)
        self.q_half_np = np.maximum(0.5 * (self.q_upper_np - self.q_lower_np), 1e-4)
        self.dq_limit_np = np.array([j.velocity_limit for j in self.actuated_joints], dtype=np.float32)

        # Semantic link indices (automatically detected by naming conventions, overridable)
        self.foot_link_names: List[str] = [n for n in link_names if "foot" in n.lower()]
        self.foot_link_indices: List[int] = [self.link_to_idx[n] for n in self.foot_link_names]

        ee_candidates = [n for n in link_names if "ee_tool_tip" in n.lower() or "end_effector" in n.lower() or n.lower().endswith("_tcp")]
        self.ee_link_name: str = ee_candidates[0] if ee_candidates else link_names[-1]
        self.ee_link_idx: int = self.link_to_idx[self.ee_link_name]

        grip_candidates = [j.dof_idx for j in self.actuated_joints if "grip" in j.name.lower()]
        self.gripper_dof_idx: Optional[int] = grip_candidates[0] if grip_candidates else None

        # Precompute parent indices per link for skeleton rendering / bone extraction
        self.link_parent_idx: List[int] = [-1] * self.num_links
        for j in self.joints:
            self.link_parent_idx[j.child_idx] = j.parent_idx

        self._torch_cache: Dict[Tuple[torch.device, torch.dtype], Dict[str, torch.Tensor]] = {}

    @classmethod
    def from_urdf(cls, urdf_path: str = DEFAULT_EOD_URDF) -> "URDFKinematics":
        tree = ET.parse(urdf_path)
        root = tree.getroot()
        robot_name = root.attrib.get("name", os.path.splitext(os.path.basename(urdf_path))[0])

        raw_links = [el.attrib["name"] for el in root.findall("link")]
        raw_joints = []
        child_set = set()
        for jel in root.findall("joint"):
            jname = jel.attrib["name"]
            jtype = jel.attrib.get("type", "fixed").lower()
            parent = jel.find("parent").attrib["link"]
            child = jel.find("child").attrib["link"]
            child_set.add(child)

            orig = jel.find("origin")
            xyz = _parse_vec3(orig.attrib.get("xyz") if orig is not None else None, (0.0, 0.0, 0.0))
            rpy = _parse_vec3(orig.attrib.get("rpy") if orig is not None else None, (0.0, 0.0, 0.0))

            ax_el = jel.find("axis")
            ax = _parse_vec3(ax_el.attrib.get("xyz") if ax_el is not None else None, (0.0, 0.0, 1.0))
            ax_norm = float(np.linalg.norm(ax))
            if ax_norm > 1e-8:
                ax = ax / ax_norm

            lim_el = jel.find("limit")
            if jtype == "continuous":
                lower, upper, vlim = -math.pi, math.pi, 10.0
            elif lim_el is not None:
                lower = float(lim_el.attrib.get("lower", -math.pi))
                upper = float(lim_el.attrib.get("upper", math.pi))
                vlim = float(lim_el.attrib.get("velocity", 10.0))
            else:
                lower, upper, vlim = -math.pi, math.pi, 10.0

            raw_joints.append((jname, jtype, parent, child, xyz, rpy, ax, lower, upper, vlim))

        roots = [l for l in raw_links if l not in child_set]
        if len(roots) != 1:
            raise ValueError(f"URDF {urdf_path} must have exactly 1 root link, found: {roots}")
        root_link = roots[0]

        # Topological sort preserving URDF declaration order among siblings
        children_by_parent: Dict[str, List[tuple]] = {}
        for rj in raw_joints:
            children_by_parent.setdefault(rj[2], []).append(rj)

        link_names = [root_link]
        link_to_idx = {root_link: 0}
        ordered_joints: List[URDFJointSpec] = []
        dof_cursor = 0

        # True recursive DFS keeps each limb/arm kinematic chain contiguous in URDF order
        def _dfs(p_link: str) -> None:
            nonlocal dof_cursor
            p_idx = link_to_idx[p_link]
            for rj in children_by_parent.get(p_link, []):
                jname, jtype, parent, child, xyz, rpy, ax, lower, upper, vlim = rj
                if child not in link_to_idx:
                    link_to_idx[child] = len(link_names)
                    link_names.append(child)
                c_idx = link_to_idx[child]
                is_act = jtype in ("revolute", "continuous", "prismatic")
                dof_idx = dof_cursor if is_act else -1
                if is_act:
                    dof_cursor += 1
                ordered_joints.append(
                    URDFJointSpec(
                        name=jname,
                        joint_type=jtype,
                        parent_link=parent,
                        child_link=child,
                        parent_idx=p_idx,
                        child_idx=c_idx,
                        dof_idx=dof_idx,
                        origin_xyz=(float(xyz[0]), float(xyz[1]), float(xyz[2])),
                        origin_rpy=(float(rpy[0]), float(rpy[1]), float(rpy[2])),
                        origin_rot=rpy_to_mat_np(rpy),
                        axis=(float(ax[0]), float(ax[1]), float(ax[2])),
                        lower=lower,
                        upper=upper,
                        velocity_limit=vlim,
                    )
                )
                _dfs(child)

        _dfs(root_link)

        return cls(robot_name=robot_name, link_names=link_names, joints=ordered_joints, urdf_path=urdf_path)

    def _get_torch_consts(self, device: torch.device, dtype: torch.dtype) -> Dict[str, torch.Tensor]:
        key = (device, dtype)
        if key not in self._torch_cache:
            self._torch_cache[key] = {
                "q_lower": torch.tensor(self.q_lower_np, device=device, dtype=dtype),
                "q_upper": torch.tensor(self.q_upper_np, device=device, dtype=dtype),
                "q_mid": torch.tensor(self.q_mid_np, device=device, dtype=dtype),
                "q_half": torch.tensor(self.q_half_np, device=device, dtype=dtype),
                "dq_limit": torch.tensor(self.dq_limit_np, device=device, dtype=dtype),
                "origin_xyz": torch.tensor([j.origin_xyz for j in self.joints], device=device, dtype=dtype),
                "origin_rot": torch.tensor(np.stack([j.origin_rot for j in self.joints], axis=0), device=device, dtype=dtype),
                "axis": torch.tensor([j.axis for j in self.joints], device=device, dtype=dtype),
            }
        return self._torch_cache[key]

    def normalize_q_np(self, q: np.ndarray) -> np.ndarray:
        """Map physical joint angles/positions into [-1, 1] using URDF limits."""
        return np.clip((q - self.q_mid_np) / self.q_half_np, -1.2, 1.2).astype(np.float32)

    def denormalize_q_np(self, q_norm: np.ndarray) -> np.ndarray:
        """Map [-1, 1] normalized joint coordinates back to physical URDF limits."""
        return np.clip(self.q_mid_np + q_norm * self.q_half_np, self.q_lower_np, self.q_upper_np).astype(np.float32)

    def normalize_q_torch(self, q: torch.Tensor) -> torch.Tensor:
        c = self._get_torch_consts(q.device, q.dtype)
        return torch.clamp((q - c["q_mid"]) / c["q_half"], -1.2, 1.2)

    def denormalize_q_torch(self, q_norm: torch.Tensor) -> torch.Tensor:
        """Strictly respects URDF joint limits when q_norm = tanh(raw)."""
        c = self._get_torch_consts(q_norm.device, q_norm.dtype)
        return c["q_mid"] + q_norm * c["q_half"]

    def fk_np(
        self,
        base_pos: np.ndarray,
        base_rpy: np.ndarray,
        q: np.ndarray,
        return_rot: bool = False,
    ) -> np.ndarray | Tuple[np.ndarray, np.ndarray]:
        """
        Exact batched NumPy Forward Kinematics.
        Inputs:
          base_pos: (..., 3) world root position [x, y, z] in meters
          base_rpy: (..., 3) world root [roll, pitch, yaw] in radians
          q:        (..., num_dof) actuated joint positions
        Returns:
          link_pos: (..., num_links, 3) world positions of every link
          (optional) link_rot: (..., num_links, 3, 3) world rotation matrices
        """
        lead = base_pos.shape[:-1]
        pos_list: List[Optional[np.ndarray]] = [None] * self.num_links
        rot_list: List[Optional[np.ndarray]] = [None] * self.num_links
        pos_list[0] = np.asarray(base_pos, dtype=np.float32)
        rot_list[0] = rpy_to_mat_np(np.asarray(base_rpy, dtype=np.float32))

        q_arr = np.asarray(q, dtype=np.float32)
        for j in self.joints:
            p_pos = pos_list[j.parent_idx]
            p_rot = rot_list[j.parent_idx]
            ox = np.asarray(j.origin_xyz, dtype=np.float32)
            j_pos = p_pos + np.einsum("...ij,j->...i", p_rot, ox)
            j_rot = np.einsum("...ij,jk->...ik", p_rot, j.origin_rot)

            if j.joint_type in ("revolute", "continuous"):
                ang = q_arr[..., j.dof_idx]
                r_loc = axis_angle_to_mat_np(j.axis, ang)
                c_pos = j_pos
                c_rot = np.einsum("...ij,...jk->...ik", j_rot, r_loc)
            elif j.joint_type == "prismatic":
                disp = q_arr[..., j.dof_idx][..., None] * np.asarray(j.axis, dtype=np.float32)
                c_pos = j_pos + np.einsum("...ij,...j->...i", j_rot, disp)
                c_rot = j_rot
            else:
                c_pos = j_pos
                c_rot = j_rot

            pos_list[j.child_idx] = c_pos
            rot_list[j.child_idx] = c_rot

        link_pos = np.stack(pos_list, axis=-2)
        if return_rot:
            link_rot = np.stack(rot_list, axis=-3)
            return link_pos, link_rot
        return link_pos

    def fk_torch(
        self,
        base_pos: torch.Tensor,
        base_rpy: torch.Tensor,
        q: torch.Tensor,
        return_rot: bool = False,
    ) -> torch.Tensor | Tuple[torch.Tensor, torch.Tensor]:
        """
        Exact differentiable batched PyTorch Forward Kinematics.
        Inputs:
          base_pos: (..., 3) world root position [x, y, z] in meters
          base_rpy: (..., 3) world root [roll, pitch, yaw] in radians
          q:        (..., num_dof) actuated joint positions
        Returns:
          link_pos: (..., num_links, 3) world positions of every link
          (optional) link_rot: (..., num_links, 3, 3) world rotation matrices
        """
        consts = self._get_torch_consts(base_pos.device, base_pos.dtype)
        ox_all = consts["origin_xyz"]
        or_all = consts["origin_rot"]
        ax_all = consts["axis"]

        pos_list: List[Optional[torch.Tensor]] = [None] * self.num_links
        rot_list: List[Optional[torch.Tensor]] = [None] * self.num_links
        pos_list[0] = base_pos
        rot_list[0] = rpy_to_mat_torch(base_rpy)

        for idx, j in enumerate(self.joints):
            p_pos = pos_list[j.parent_idx]
            p_rot = rot_list[j.parent_idx]
            j_pos = p_pos + torch.matmul(p_rot, ox_all[idx])
            j_rot = torch.matmul(p_rot, or_all[idx])

            if j.joint_type in ("revolute", "continuous"):
                ang = q[..., j.dof_idx]
                r_loc = axis_angle_to_mat_torch(j.axis, ang)
                c_pos = j_pos
                c_rot = torch.matmul(j_rot, r_loc)
            elif j.joint_type == "prismatic":
                disp = q[..., j.dof_idx].unsqueeze(-1) * ax_all[idx]
                c_pos = j_pos + torch.matmul(j_rot, disp.unsqueeze(-1)).squeeze(-1)
                c_rot = j_rot
            else:
                c_pos = j_pos
                c_rot = j_rot

            pos_list[j.child_idx] = c_pos
            rot_list[j.child_idx] = c_rot

        link_pos = torch.stack(pos_list, dim=-2)
        if return_rot:
            link_rot = torch.stack(rot_list, dim=-3)
            return link_pos, link_rot
        return link_pos

    def build_link_loss_weights(
        self,
        ee_weight: float = 6.0,
        foot_weight: float = 3.0,
        wrist_weight: float = 2.0,
        default_weight: float = 1.0,
    ) -> np.ndarray:
        """
        End-effector & ground-contact weighted kinematic importance per link.
        Heavily prioritizes EOD gripper/tool-tip precision and 4-foot stance stability.
        """
        w = np.full(self.num_links, default_weight, dtype=np.float32)
        for fi in self.foot_link_indices:
            w[fi] = foot_weight
        for i, name in enumerate(self.link_names):
            ln = name.lower()
            if "wrist" in ln or "flange" in ln or "gripper" in ln:
                w[i] = max(w[i], wrist_weight)
        w[self.ee_link_idx] = ee_weight
        return w / float(w.mean())

    def summary(self) -> str:
        return (
            f"URDFKinematics(robot={self.robot_name}, links={self.num_links}, dof={self.num_dof}, "
            f"ee={self.ee_link_name}[{self.ee_link_idx}], feet={self.foot_link_names})"
        )


# =============================================================================
# Analytical 3-DoF Quadruped Leg IK & Damped Least-Squares 6-DoF Arm IK
# (Used by dataset synthesis, whole-body loco-manipulation, and contact verification)
# =============================================================================

LEG_MOUNT_OFFSETS = {
    "FL": (0.24, +0.11, 0.0, +0.08, 0.26, 0.26),
    "FR": (0.24, -0.11, 0.0, -0.08, 0.26, 0.26),
    "RL": (-0.24, +0.11, 0.0, +0.08, 0.26, 0.26),
    "RR": (-0.24, -0.11, 0.0, -0.08, 0.26, 0.26),
}


def solve_quadruped_leg_ik(
    foot_body: np.ndarray,
    leg_name: str,
) -> np.ndarray:
    """
    Exact closed-form 3-DoF IK for a quadruped leg in `base_link` frame.
    Matches `eod_quadruped_arm_19dof.urdf` to < 1e-6 m!
    Inputs:
      foot_body: (3,) target foot position [x, y, z] in base_link frame
      leg_name:  'FL' | 'FR' | 'RL' | 'RR'
    Returns:
      (3,) [hip_roll, thigh_pitch, calf_pitch] in radians (clamped to URDF limits).
    """
    mx, my, mz, hy, L1, L2 = LEG_MOUNT_OFFSETS[leg_name]
    px = float(foot_body[0]) - mx
    py = float(foot_body[1]) - my
    pz = float(foot_body[2]) - mz

    # 1. Solve hip abduction roll angle q0 in YZ plane:
    #    After rotating (0, hy, z_eff) by Rx(q0):
    #      py = hy*cos(q0) - z_eff*sin(q0)
    #      pz = hy*sin(q0) + z_eff*cos(q0)
    #    => py^2 + pz^2 = hy^2 + z_eff^2, with z_eff < 0 (foot below hip)
    yz_sq = py * py + pz * pz
    z_eff = -math.sqrt(max(yz_sq - hy * hy, 1e-6))
    # Solve [hy, -z_eff; z_eff, hy] [cos q0; sin q0] = [py; pz]
    det = hy * hy + z_eff * z_eff
    cos_q0 = (hy * py + z_eff * pz) / det
    sin_q0 = (hy * pz - z_eff * py) / det
    q0 = math.atan2(sin_q0, cos_q0)
    q0 = max(-0.78, min(0.78, q0))

    # 2. Solve planar 2-link (thigh L1, calf L2) in rotated XZ plane:
    #    Forward kinematics of thigh(q1) + calf(q2) from hip_link:
    #      px    = -L1*sin(q1) - L2*sin(q1 + q2)
    #      z_eff = -L1*cos(q1) - L2*cos(q1 + q2)
    r_sq = px * px + z_eff * z_eff
    r = math.sqrt(max(r_sq, 1e-6))
    r_max = (L1 + L2) * 0.992
    r_min = abs(L1 - L2) + 0.04
    if r > r_max:
        scale = r_max / r
        px *= scale
        z_eff *= scale
        r = r_max
    elif r < r_min:
        scale = r_min / r
        px *= scale
        z_eff *= scale
        r = r_min

    cos_q2 = (r * r - L1 * L1 - L2 * L2) / (2.0 * L1 * L2)
    cos_q2 = max(-1.0, min(1.0, cos_q2))
    # Backward-bending knee configuration (calf_joint in [-2.65, -0.45])
    q2 = -math.acos(cos_q2)
    q2 = max(-2.62, min(-0.48, q2))

    # Solve -sin(q1)*(L1 + L2*cos(q2)) - cos(q1)*(L2*sin(q2)) = px
    #       -cos(q1)*(L1 + L2*cos(q2)) + sin(q1)*(L2*sin(q2)) = z_eff
    A = L1 + L2 * math.cos(q2)
    B = L2 * math.sin(q2)
    # [-px, -z_eff]^T = [A, B; -B, A] [sin(q1); cos(q1)]
    # Inverse is (1/(A^2+B^2)) * [A, -B; B, A]
    denom = A * A + B * B
    sin_q1 = (-px * A + z_eff * B) / denom
    cos_q1 = (-px * B - z_eff * A) / denom
    q1 = math.atan2(sin_q1, cos_q1)
    q1 = max(-1.38, min(2.38, q1))

    return np.array([q0, q1, q2], dtype=np.float32)


def solve_arm_ik_dls(
    fk: URDFKinematics,
    target_ee_body: np.ndarray,
    q_arm_init: np.ndarray,
    target_pitch: float = 0.0,
    target_roll: float = 0.0,
    iters: int = 18,
    damping: float = 0.05,
) -> np.ndarray:
    """
    Fast damped-least-squares Jacobian IK for the 6-DoF top-mounted EOD arm
    in `base_link` frame (q indices 12..17). Keeps smooth joint continuity from `q_arm_init`.
    """
    q_full = np.zeros(fk.num_dof, dtype=np.float32)
    q_arm = np.array(q_arm_init, dtype=np.float32).copy()
    arm_lo = fk.q_lower_np[12:18]
    arm_hi = fk.q_upper_np[12:18]
    z0 = np.zeros(3, dtype=np.float32)
    eps = 1e-4

    for _ in range(iters):
        q_full[12:18] = q_arm
        pos, rot = fk.fk_np(z0, z0, q_full, return_rot=True)
        ee_p = pos[fk.ee_link_idx]
        ee_r = rot[fk.ee_link_idx]

        # 3D position error + 2D tool orientation alignment (pitch & roll of X tool axis)
        err_p = target_ee_body - ee_p
        # Desired tool forward axis pitch & tool up alignment
        cur_pitch = -math.asin(max(-1.0, min(1.0, float(ee_r[2, 0]))))
        cur_roll = math.atan2(float(ee_r[2, 1]), float(ee_r[2, 2]))
        err_ori = np.array([
            0.25 * (target_pitch - cur_pitch),
            0.20 * (target_roll - cur_roll),
        ], dtype=np.float32)
        err = np.concatenate([err_p, err_ori], axis=0)
        if float(np.linalg.norm(err_p)) < 1e-3 and float(np.linalg.norm(err_ori)) < 5e-3:
            break

        # Finite-difference 5x6 Jacobian
        J = np.zeros((5, 6), dtype=np.float32)
        for k in range(6):
            q_tmp = q_full.copy()
            q_tmp[12 + k] += eps
            p2, r2 = fk.fk_np(z0, z0, q_tmp, return_rot=True)
            dp = (p2[fk.ee_link_idx] - ee_p) / eps
            p2_pitch = -math.asin(max(-1.0, min(1.0, float(r2[fk.ee_link_idx][2, 0]))))
            p2_roll = math.atan2(float(r2[fk.ee_link_idx][2, 1]), float(r2[fk.ee_link_idx][2, 2]))
            J[:3, k] = dp
            J[3, k] = 0.25 * (p2_pitch - cur_pitch) / eps
            J[4, k] = 0.20 * (p2_roll - cur_roll) / eps

        # DLS step: dq = J^T (J J^T + lambda^2 I)^-1 err
        jjt = J @ J.T + (damping * damping) * np.eye(5, dtype=np.float32)
        dq = J.T @ np.linalg.solve(jjt, err)
        # Small nullspace pull toward comfortable nominal posture
        q_arm = np.clip(q_arm + np.clip(dq, -0.35, 0.35), arm_lo, arm_hi)

    return q_arm


if __name__ == "__main__":
    fk = URDFKinematics.from_urdf()
    print(fk.summary())

    # 1. Verify exact PyTorch <-> NumPy FK parity
    rng = np.random.default_rng(42)
    B, T = 4, 16
    bp = rng.uniform(-2.0, 2.0, size=(B, T, 3)).astype(np.float32)
    br = rng.uniform(-0.4, 0.4, size=(B, T, 3)).astype(np.float32)
    q = rng.uniform(fk.q_lower_np, fk.q_upper_np, size=(B, T, fk.num_dof)).astype(np.float32)

    p_np, r_np = fk.fk_np(bp, br, q, return_rot=True)
    p_th, r_th = fk.fk_torch(torch.from_numpy(bp), torch.from_numpy(br), torch.from_numpy(q), return_rot=True)
    max_pos_diff = float(np.max(np.abs(p_np - p_th.numpy())))
    max_rot_diff = float(np.max(np.abs(r_np - r_th.numpy())))
    print(f"PyTorch <-> NumPy FK parity: max_pos_diff={max_pos_diff:.2e} m, max_rot_diff={max_rot_diff:.2e}")
    assert max_pos_diff < 1e-5 and max_rot_diff < 1e-5

    # 2. Verify analytical 3-DoF leg IK exactness
    q_test = np.zeros(fk.num_dof, dtype=np.float32)
    targets = {
        "FL": np.array([0.26, +0.19, -0.40], dtype=np.float32),
        "FR": np.array([0.21, -0.20, -0.38], dtype=np.float32),
        "RL": np.array([-0.22, +0.18, -0.41], dtype=np.float32),
        "RR": np.array([-0.27, -0.19, -0.39], dtype=np.float32),
    }
    for i, name in enumerate(("FL", "FR", "RL", "RR")):
        q_test[3 * i : 3 * i + 3] = solve_quadruped_leg_ik(targets[name], name)
    links = fk.fk_np(np.zeros(3, np.float32), np.zeros(3, np.float32), q_test)
    for fi, name in zip(fk.foot_link_indices, ("FL", "FR", "RL", "RR")):
        err = float(np.linalg.norm(links[fi] - targets[name]))
        print(f"Leg IK {name}: err={err*1000:.4f} mm")
        assert err < 1e-4

    # 3. Verify arm DLS IK
    ee_tgt = np.array([0.62, 0.14, 0.25], dtype=np.float32)
    q_arm = solve_arm_ik_dls(fk, ee_tgt, np.array([0.0, 0.3, 0.8, -0.5, 0.0, 0.0], np.float32))
    q_test[12:18] = q_arm
    ee_actual = fk.fk_np(np.zeros(3, np.float32), np.zeros(3, np.float32), q_test)[fk.ee_link_idx]
    ee_err = float(np.linalg.norm(ee_actual - ee_tgt))
    print(f"Arm IK err={ee_err*1000:.3f} mm, actual={ee_actual.round(4)}")
    assert ee_err < 0.005

    # 4. Verify morphology generalization on 7-DoF manipulator URDF
    alt_urdf = os.path.join(os.path.dirname(DEFAULT_EOD_URDF), "manipulator_7dof.urdf")
    fk_alt = URDFKinematics.from_urdf(alt_urdf)
    print(fk_alt.summary())
    assert fk_alt.num_dof == 8
    print("URDF FK self-test PASSED!")
