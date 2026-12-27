import math
import numpy as np
import torch


def _project_so3(R: np.ndarray) -> np.ndarray:
    """Gram-Schmidt projection onto exact SO(3) in float64."""
    c0 = R[:, 0]
    n0 = np.linalg.norm(c0)
    c0 = c0 / n0 if n0 > 1e-12 else np.array([1.0, 0.0, 0.0], dtype=np.float64)
    c1 = R[:, 1] - np.dot(c0, R[:, 1]) * c0
    n1 = np.linalg.norm(c1)
    c1 = c1 / n1 if n1 > 1e-12 else np.array([0.0, 1.0, 0.0], dtype=np.float64)
    c2 = np.cross(c0, c1)
    return np.column_stack((c0, c1, c2))


def _so3_log(R: np.ndarray) -> np.ndarray:
    """Exact SO(3) logarithm (rotation vector in R^3) in float64."""
    R = _project_so3(R)
    tr = float(np.trace(R))
    cos_th = max(-1.0, min(1.0, 0.5 * (tr - 1.0)))
    th = math.acos(cos_th)
    vee = 0.5 * np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]], dtype=np.float64)
    if th < 1e-6:
        return vee * (1.0 + (th * th) / 6.0)
    sin_th = math.sin(th)
    if abs(sin_th) < 1e-6:
        diag = np.clip(0.5 * (np.diag(R) + 1.0), 0.0, 1.0)
        axis = np.sqrt(diag)
        idx = int(np.argmax(axis))
        for k in range(3):
            if k != idx and R[idx, k] < 0.0:
                axis[k] = -axis[k]
        n = np.linalg.norm(axis)
        axis = axis / n if n > 1e-12 else np.array([1.0, 0.0, 0.0], dtype=np.float64)
        return axis * th
    return vee * (th / sin_th)


def _so3_exp(w: np.ndarray) -> np.ndarray:
    """Exact SO(3) exponential using half-angle 1 - cos(th) = 2 sin^2(th/2) in float64."""
    th2 = float(np.dot(w, w))
    th = math.sqrt(th2)
    K = np.array(
        [[0.0, -w[2], w[1]], [w[2], 0.0, -w[0]], [-w[1], w[0], 0.0]],
        dtype=np.float64,
    )
    if th < 1e-6:
        A = 1.0 - th2 / 6.0
        B = 0.5 - th2 / 24.0
    else:
        s_half = math.sin(0.5 * th)
        A = math.sin(th) / th
        B = (2.0 * s_half * s_half) / th2
    return _project_so3(np.eye(3, dtype=np.float64) + A * K + B * (K @ K))


def _w2c_to_c2w(R_t, T_t):
    R = R_t.detach().cpu().numpy().astype(np.float64)
    T = T_t.detach().cpu().numpy().astype(np.float64).reshape(3)
    R = _project_so3(R)
    R_wc = R.T
    C = -R_wc @ T
    return R_wc, C


def _write_c2w_to_camera(cam, R_wc: np.ndarray, C: np.ndarray):
    R_wc = _project_so3(R_wc)
    R_cw = R_wc.T
    T_cw = -(R_cw @ C)
    R_t = torch.from_numpy(R_cw.astype(np.float32)).to(device=cam.R.device, dtype=cam.R.dtype)
    T_t = torch.from_numpy(T_cw.astype(np.float32)).to(device=cam.T.device, dtype=cam.T.dtype)
    cam.update_RT(R_t, T_t)


def _min_arc_rotation(u: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Minimal SO(3) rotation mapping unit vector u to unit vector v in float64."""
    c = float(np.clip(np.dot(u, v), -1.0, 1.0))
    if c > 1.0 - 1e-10:
        return np.eye(3, dtype=np.float64)
    axis = np.cross(u, v)
    s = float(np.linalg.norm(axis))
    if s < 1e-10:
        return np.eye(3, dtype=np.float64)
    angle = math.atan2(s, c)
    return _so3_exp((axis / s) * angle)


class NonKFPosePropagator:
    """Propagates backend BA keyframe pose corrections to non-keyframe poses.

    Modes:
      - 'none': disabled (non-KFs remain at tracking-time poses)
      - 'ref_se3': one-sided rigid SE(3) anchoring to preceding keyframe
      - 'se3_bridge': two-sided SE(3) geodesic closure between bracketing KFs + online trailing anchoring
      - 'sim3_bridge': two-sided baseline-scale + SE(3) geodesic closure between bracketing KFs
                       + online trailing anchoring (handles monocular Initial BA scale shifts smoothly)
      - 'sim3_conformal': conformal 3D similarity (scale + chord rotation) + SE(3) orientation closure
    """

    def __init__(self, mode: str = "sim3_bridge"):
        self.mode = (mode or "none").strip().lower()
        # frame_idx -> (prev_idx, R_rel_64, t_rel_64) in prev frame's local C2W coords
        self.rel_steps = {}
        # Deferred GPU tensor snapshots to avoid per-frame D2H sync during tracking
        self._pending_steps = {}
        # Pure-GPU relative transforms for zero-sync online trailing propagation
        self._gpu_rel_steps = {}

    def reset(self):
        self.rel_steps.clear()
        self._pending_steps.clear()
        self._gpu_rel_steps.clear()

    def record_step(self, prev_idx: int, prev_R, prev_T, cur_idx: int, cur_R, cur_T):
        if self.mode == "none":
            return
        pR = prev_R.detach().clone()
        pT = prev_T.detach().clone()
        cR = cur_R.detach().clone()
        cT = cur_T.detach().clone()
        self._pending_steps[int(cur_idx)] = (int(prev_idx), pR, pT, cR, cT)
        with torch.no_grad():
            R_wp = pR.T
            C_p = -(R_wp @ pT)
            R_wc = cR.T
            C_c = -(R_wc @ cT)
            R_rel = R_wp.T @ R_wc
            t_rel = R_wp.T @ (C_c - C_p)
            self._gpu_rel_steps[int(cur_idx)] = (int(prev_idx), R_rel.contiguous(), t_rel.contiguous())

    def propagate_trailing_gpu(self, cameras: dict, kf_indices):
        """Zero-sync pure-GPU online trailing SE(3) propagation from the latest keyframe."""
        if self.mode == "none" or not kf_indices:
            return
        k_last = max(int(k) for k in kf_indices if int(k) in cameras)
        trailing = sorted(int(fid) for fid in cameras.keys() if int(fid) > k_last)
        if not trailing:
            return
        with torch.no_grad():
            cam_k = cameras[k_last]
            R_map = {k_last: cam_k.R.detach().T}
            C_map = {k_last: -(cam_k.R.detach().T @ cam_k.T.detach())}
            for fid in trailing:
                step = self._gpu_rel_steps.get(fid)
                if step is None or step[0] not in R_map:
                    break
                p_id, R_rel, t_rel = step
                R_prev = R_map[p_id]
                R_cur = R_prev @ R_rel
                C_cur = C_map[p_id] + (R_prev @ t_rel)
                R_map[fid] = R_cur
                C_map[fid] = C_cur
                R_cw = R_cur.T
                T_cw = -(R_cw @ C_cur)
                cameras[fid].update_RT(R_cw, T_cw)

    def _flush_pending(self):
        if not self._pending_steps:
            return
        for cur_idx, (prev_idx, prev_R, prev_T, cur_R, cur_T) in self._pending_steps.items():
            R_wp, C_p = _w2c_to_c2w(prev_R, prev_T)
            R_wc, C_c = _w2c_to_c2w(cur_R, cur_T)
            R_rel = _project_so3(R_wp.T @ R_wc)
            t_rel = R_wp.T @ (C_c - C_p)
            self.rel_steps[cur_idx] = (prev_idx, R_rel, t_rel)
        self._pending_steps.clear()

    def _chain_from_anchor(self, start_id: int, R_start: np.ndarray, C_start: np.ndarray, frame_ids):
        R_map = {start_id: R_start}
        C_map = {start_id: C_start}
        s_map = {start_id: 0.0}
        for fid in frame_ids:
            step = self.rel_steps.get(fid)
            if step is not None and step[0] in R_map:
                p_id, R_rel, t_rel = step
                R_cur = _project_so3(R_map[p_id] @ R_rel)
                C_cur = C_map[p_id] + R_map[p_id] @ t_rel
                ds = float(np.linalg.norm(t_rel))
                s_cur = s_map[p_id] + ds
            else:
                return None, None, None
            R_map[fid] = R_cur
            C_map[fid] = C_cur
            s_map[fid] = s_cur
        return R_map, C_map, s_map

    def propagate(self, cameras: dict, kf_indices, updated_kfs=None):
        if self.mode == "none" or not kf_indices:
            return
        self._flush_pending()
        kf_sorted = sorted(set(int(k) for k in kf_indices if int(k) in cameras))
        if not kf_sorted:
            return
        updated_set = set(int(k) for k in updated_kfs) if updated_kfs is not None else None
        all_ids = sorted(int(i) for i in cameras.keys())

        # 1. Interior segments [k_a, k_b]
        for s_idx in range(len(kf_sorted) - 1):
            ka = kf_sorted[s_idx]
            kb = kf_sorted[s_idx + 1]
            if updated_set is not None and (ka not in updated_set) and (kb not in updated_set):
                continue
            seg_nonkf = [fid for fid in all_ids if ka < fid < kb]
            if not seg_nonkf:
                continue
            R_ka, C_ka = _w2c_to_c2w(cameras[ka].R, cameras[ka].T)
            R_kb, C_kb = _w2c_to_c2w(cameras[kb].R, cameras[kb].T)

            chain_ids = seg_nonkf + [kb]
            R_tilde, C_tilde, s_map = self._chain_from_anchor(ka, R_ka, C_ka, chain_ids)
            if R_tilde is None:
                continue

            if self.mode == "ref_se3":
                for fid in seg_nonkf:
                    _write_c2w_to_camera(cameras[fid], R_tilde[fid], C_tilde[fid])
                continue

            # Two-sided closure (se3_bridge, sim3_bridge, or sim3_conformal)
            R_err = R_tilde[kb].T @ R_kb
            w_err = _so3_log(R_err)
            s_total = s_map[kb]
            n_span = float(kb - ka)

            scale = 1.0
            R_chord = np.eye(3, dtype=np.float64)
            if self.mode in ("sim3_bridge", "sim3_conformal"):
                v_track = C_tilde[kb] - C_ka
                v_ba = C_kb - C_ka
                d_track = float(np.linalg.norm(v_track))
                d_ba = float(np.linalg.norm(v_ba))
                if d_track > 1e-4 and s_total > 1e-4 and (d_track / s_total) > 0.30:
                    scale = max(0.4, min(2.5, d_ba / d_track))
                    if self.mode == "sim3_conformal" and d_ba > 1e-4:
                        R_chord = _min_arc_rotation(v_track / d_track, v_ba / d_ba)

            C_kb_scaled = C_ka + scale * (R_chord @ (C_tilde[kb] - C_ka))
            dc = C_kb - C_kb_scaled

            for fid in seg_nonkf:
                alpha = (s_map[fid] / s_total) if s_total > 1e-6 else ((fid - ka) / n_span)
                R_closed = _project_so3(R_tilde[fid] @ _so3_exp(alpha * w_err))
                C_scaled = C_ka + scale * (R_chord @ (C_tilde[fid] - C_ka))
                C_closed = C_scaled + alpha * dc
                _write_c2w_to_camera(cameras[fid], R_closed, C_closed)

        # 2. Trailing frames after last keyframe (online 1-sided SE(3) anchoring to post-BA frame)
        k_last = kf_sorted[-1]
        if updated_set is None or (k_last in updated_set):
            trailing = [fid for fid in all_ids if fid > k_last]
            if trailing:
                R_kl, C_kl = _w2c_to_c2w(cameras[k_last].R, cameras[k_last].T)
                R_tilde, C_tilde, _ = self._chain_from_anchor(k_last, R_kl, C_kl, trailing)
                if R_tilde is not None:
                    for fid in trailing:
                        _write_c2w_to_camera(cameras[fid], R_tilde[fid], C_tilde[fid])
