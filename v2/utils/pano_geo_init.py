import time
from typing import Optional, Tuple

import cv2
import numpy as np
import torch
import torch.nn.functional as F


def _px_to_sphere_rays(xy: np.ndarray, W: int, H: int) -> np.ndarray:
    """Convert pixel coordinates (x, y) to unit spherical rays using exact gaussian_model.py convention."""
    theta = (xy[:, 0] / float(W) - 0.5) * (2.0 * np.pi)
    phi = (0.5 - xy[:, 1] / float(H)) * np.pi
    cos_phi = np.cos(phi)
    u = np.stack(
        [cos_phi * np.sin(theta), -np.sin(phi), cos_phi * np.cos(theta)],
        axis=-1,
    )
    return u.astype(np.float64)


def _symmetric_epipolar_err(E: np.ndarray, u0: np.ndarray, u1: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute symmetric angular epipolar error (sin-angle approx) for unit rays u0, u1."""
    Eu0 = u0 @ E.T
    Etu1 = u1 @ E
    r = np.abs(np.sum(u1 * Eu0, axis=-1))
    d1 = np.sqrt(np.sum(Eu0 * Eu0, axis=-1) + 1e-8)
    d0 = np.sqrt(np.sum(Etu1 * Etu1, axis=-1) + 1e-8)
    err = 0.5 * (r / d1 + r / d0)
    return err, d0, d1


def _estimate_spherical_E_and_triangulate(
    u0: np.ndarray,
    u1: np.ndarray,
    n_iters: int = 512,
    thresh_rad: float = 0.008,
    seed: int = 42,
):
    """Vectorized CPU 9x9 eigh Spherical 8-Point MSAC + 3-pass Huber-IRLS DLT + closed-form S^2 triangulation."""
    N = u0.shape[0]
    if N < 30:
        return None

    rng = np.random.default_rng(seed)

    # float32 design matrix A: u1^T E u0 = 0
    u0_32 = u0.astype(np.float32)
    u1_32 = u1.astype(np.float32)
    A32 = np.empty((N, 9), dtype=np.float32)
    A32[:, 0] = u1_32[:, 0] * u0_32[:, 0]
    A32[:, 1] = u1_32[:, 0] * u0_32[:, 1]
    A32[:, 2] = u1_32[:, 0] * u0_32[:, 2]
    A32[:, 3] = u1_32[:, 1] * u0_32[:, 0]
    A32[:, 4] = u1_32[:, 1] * u0_32[:, 1]
    A32[:, 5] = u1_32[:, 1] * u0_32[:, 2]
    A32[:, 6] = u1_32[:, 2] * u0_32[:, 0]
    A32[:, 7] = u1_32[:, 2] * u0_32[:, 1]
    A32[:, 8] = u1_32[:, 2] * u0_32[:, 2]

    # Sample distinct 8-point subsets
    idx = np.array([rng.choice(N, 8, replace=False) for _ in range(n_iters)], dtype=np.int64)
    Ab = A32[idx]  # [M, 8, 9]
    ATA = np.einsum("mni,mnj->mij", Ab, Ab)  # [M, 9, 9]
    _, evecs = np.linalg.eigh(ATA)
    E_raw = evecs[:, :, 0].reshape(n_iters, 3, 3)

    # Project onto Essential manifold (1, 1, 0)
    U_b, _, Vt_b = np.linalg.svd(E_raw)
    E_all = U_b[:, :, :2] @ Vt_b[:, :2, :]  # [M, 3, 3]

    # Truncated quadratic MSAC score
    t2 = np.float32(thresh_rad * thresh_rad)
    # Chunked evaluation keeps L3 cache hot
    best_score = np.inf
    best_idx = 0
    chunk = 128
    u0_T = u0_32.T  # [3, N]
    u1_T = u1_32.T  # [3, N]
    for s in range(0, n_iters, chunk):
        e_chunk = E_all[s : s + chunk]  # [C, 3, 3]
        Eu0 = np.matmul(e_chunk, u0_T)  # [C, 3, N]
        Etu1 = np.matmul(np.swapaxes(e_chunk, 1, 2), u1_T)  # [C, 3, N]
        r = np.abs(np.sum(Eu0 * u1_T[None, :, :], axis=1))  # [C, N]
        d1 = np.sqrt(np.sum(Eu0 * Eu0, axis=1) + np.float32(1e-8))
        d0 = np.sqrt(np.sum(Etu1 * Etu1, axis=1) + np.float32(1e-8))
        err = np.float32(0.5) * (r / d1 + r / d0)
        scores = np.minimum(err * err, t2).sum(axis=1)
        loc_best = int(np.argmin(scores))
        if float(scores[loc_best]) < best_score:
            best_score = float(scores[loc_best])
            best_idx = s + loc_best

    E_best = E_all[best_idx].astype(np.float64)
    err_init, _, _ = _symmetric_epipolar_err(E_best, u0, u1)
    inl = err_init < thresh_rad
    if int(inl.sum()) < 30:
        return None

    # 3-pass float64 Huber-weighted IRLS DLT on MSAC inliers
    A64 = np.empty((N, 9), dtype=np.float64)
    A64[:, 0] = u1[:, 0] * u0[:, 0]
    A64[:, 1] = u1[:, 0] * u0[:, 1]
    A64[:, 2] = u1[:, 0] * u0[:, 2]
    A64[:, 3] = u1[:, 1] * u0[:, 0]
    A64[:, 4] = u1[:, 1] * u0[:, 1]
    A64[:, 5] = u1[:, 1] * u0[:, 2]
    A64[:, 6] = u1[:, 2] * u0[:, 0]
    A64[:, 7] = u1[:, 2] * u0[:, 1]
    A64[:, 8] = u1[:, 2] * u0[:, 2]

    A_in = A64[inl]
    u0_in = u0[inl]
    u1_in = u1[inl]
    delta = 0.002
    w = np.ones(A_in.shape[0], dtype=np.float64)
    E = E_best
    for _ in range(3):
        Aw = A_in * w[:, None]
        _, _, Vt = np.linalg.svd(Aw, full_matrices=False)
        E_cand = Vt[-1].reshape(3, 3)
        Ue, _, Vte = np.linalg.svd(E_cand)
        E = Ue[:, :2] @ Vte[:2, :]
        e_in, d0_in, d1_in = _symmetric_epipolar_err(E, u0_in, u1_in)
        huber = np.where(e_in <= delta, 1.0, np.sqrt(delta / np.maximum(e_in, 1e-12)))
        denom = np.maximum(0.5 * (d0_in + d1_in), 0.1)
        w = huber / denom

    err_all, _, _ = _symmetric_epipolar_err(E, u0, u1)
    final_inliers = err_all < thresh_rad
    if int(final_inliers.sum()) < 30:
        return None

    # Decompose E into (R1, R2) x (+t, -t)
    U, _, Vt = np.linalg.svd(E)
    if np.linalg.det(U) < 0:
        U[:, 2] *= -1.0
    if np.linalg.det(Vt) < 0:
        Vt[2, :] *= -1.0
    Wmat = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    R1 = U @ Wmat @ Vt
    R2 = U @ Wmat.T @ Vt
    if np.linalg.det(R1) < 0:
        R1 = -R1
    if np.linalg.det(R2) < 0:
        R2 = -R2
    t_unit = U[:, 2] / np.maximum(np.linalg.norm(U[:, 2]), 1e-12)

    u0_f = u0[final_inliers]
    u1_f = u1[final_inliers]

    best_sol = None
    best_ok_cnt = -1
    for Rc in (R1, R2):
        if float(np.trace(Rc)) < 0.0:
            continue
        a = u0_f @ Rc.T
        b = u1_f
        c = np.sum(a * b, axis=-1)
        denom_tri = 1.0 - c * c
        sin_par = np.sqrt(np.maximum(denom_tri, 0.0))
        safe_denom = np.where(denom_tri > 1e-10, denom_tri, 1e-10)
        for tc in (t_unit, -t_unit):
            at = a @ tc
            bt = b @ tc
            l0 = (c * bt - at) / safe_denom
            l1 = (bt - c * at) / safe_denom
            sin_epi = np.sqrt(np.maximum(1.0 - at * at, 0.0))
            ok = (
                (l0 > 0.05)
                & (l1 > 0.05)
                & (l0 < 100.0)
                & (l1 < 100.0)
                & (sin_par > 0.025)
                & (sin_epi > 0.15)
            )
            ok_cnt = int(ok.sum())
            if ok_cnt > best_ok_cnt:
                best_ok_cnt = ok_cnt
                best_sol = (Rc, tc, l0, ok, sin_par)

    if best_sol is None or best_ok_cnt < 40:
        return None

    R, t, l0, ok, sin_par = best_sol
    med_parallax_deg = float(np.degrees(np.arcsin(np.clip(np.median(sin_par[ok]), 0.0, 1.0))))
    return R, t, final_inliers, l0, ok, med_parallax_deg


def _pull_push_dense_depth_gpu(
    xy_in: np.ndarray,
    depth_in: np.ndarray,
    img_chw_gpu: torch.Tensor,
    target_med: float = 1.5,
) -> torch.Tensor:
    """GPU circular Pull-Push inverse-depth inpainting + RGB-guided bilateral smoothing."""
    device = img_chw_gpu.device
    H, W = int(img_chw_gpu.shape[1]), int(img_chw_gpu.shape[2])
    Hp, Wp = max(1, H // 2), max(1, W // 2)

    xy_t = torch.from_numpy(xy_in.astype(np.float32)).to(device=device)
    d_t = torch.from_numpy(depth_in.astype(np.float32)).to(device=device).clamp_min(1e-3)
    inv_d_t = 1.0 / d_t

    ix = torch.clamp(torch.round(xy_t[:, 0] * (Wp / float(W))).long(), 0, Wp - 1)
    iy = torch.clamp(torch.round(xy_t[:, 1] * (Hp / float(H))).long(), 0, Hp - 1)
    flat = iy * Wp + ix

    num0 = torch.zeros(Hp * Wp, device=device, dtype=torch.float32)
    den0 = torch.zeros(Hp * Wp, device=device, dtype=torch.float32)
    num0.scatter_add_(0, flat, inv_d_t)
    den0.scatter_add_(0, flat, torch.ones_like(inv_d_t))

    num_pyr = [num0.view(1, 1, Hp, Wp)]
    den_pyr = [den0.view(1, 1, Hp, Wp)]

    # Pull (circular horiz, replicate vert, sum-pooling via avg_pool2d * 9)
    while min(num_pyr[-1].shape[2], num_pyr[-1].shape[3]) > 6:
        cur_n = F.pad(num_pyr[-1], (1, 1, 0, 0), mode="circular")
        cur_n = F.pad(cur_n, (0, 0, 1, 1), mode="replicate")
        cur_d = F.pad(den_pyr[-1], (1, 1, 0, 0), mode="circular")
        cur_d = F.pad(cur_d, (0, 0, 1, 1), mode="replicate")
        nxt_n = F.avg_pool2d(cur_n, kernel_size=3, stride=2, padding=0) * 9.0
        nxt_d = F.avg_pool2d(cur_d, kernel_size=3, stride=2, padding=0) * 9.0
        num_pyr.append(nxt_n)
        den_pyr.append(nxt_d)

    # Coarsest fill
    cn = num_pyr[-1]
    cd = den_pyr[-1]
    global_inv = (inv_d_t.median()).clamp_min(1e-3)
    val = torch.where(cd > 1e-6, cn / cd.clamp_min(1e-6), torch.full_like(cn, float(global_inv.item())))

    # Push coarse-to-fine with smooth observation weight
    for lvl in range(len(num_pyr) - 2, -1, -1):
        ln = num_pyr[lvl]
        ld = den_pyr[lvl]
        lh, lw = int(ln.shape[2]), int(ln.shape[3])
        # Circular horizontal pad before bilinear upsample removes wrap seam
        v_pad = F.pad(val, (1, 1, 0, 0), mode="circular")
        v_up_pad = F.interpolate(v_pad, size=(lh, lw + 2), mode="bilinear", align_corners=False)
        v_up = v_up_pad[:, :, :, 1:-1]
        l_val = torch.where(ld > 1e-6, ln / ld.clamp_min(1e-6), v_up)
        w_obs = ld / (ld + 0.25)
        val = w_obs * l_val + (1.0 - w_obs) * v_up

    # Upsample to full (H, W) with circular wrap
    val_pad = F.pad(val, (1, 1, 0, 0), mode="circular")
    inv_d = F.interpolate(val_pad, size=(H, W + 2), mode="bilinear", align_corners=False)[:, :, :, 1:-1]

    # 3 passes of 8-neighbor circular-padded RGB-guided bilateral smoothing
    g = (
        0.299 * img_chw_gpu[0]
        + 0.587 * img_chw_gpu[1]
        + 0.114 * img_chw_gpu[2]
    ).view(1, 1, H, W).float()
    g_pad = F.pad(g, (1, 1, 0, 0), mode="circular")
    g_pad = F.pad(g_pad, (0, 0, 1, 1), mode="replicate")

    nbr_weights = []
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            if dy == 0 and dx == 0:
                continue
            sp_w = 1.0 if (dy == 0 or dx == 0) else 0.7071
            g_n = g_pad[:, :, 1 + dy : 1 + dy + H, 1 + dx : 1 + dx + W]
            dg = g_n - g
            nbr_weights.append((dy, dx, sp_w * torch.exp(-80.0 * dg * dg)))

    for _ in range(3):
        v_p = F.pad(inv_d, (1, 1, 0, 0), mode="circular")
        v_p = F.pad(v_p, (0, 0, 1, 1), mode="replicate")
        acc = inv_d.clone()
        w_sum = torch.ones_like(inv_d)
        for dy, dx, w_n in nbr_weights:
            v_n = v_p[:, :, 1 + dy : 1 + dy + H, 1 + dx : 1 + dx + W]
            acc = acc + w_n * v_n
            w_sum = w_sum + w_n
        inv_d = acc / w_sum

    depth = 1.0 / inv_d.squeeze(0).squeeze(0).clamp_min(1e-3)
    med = torch.median(depth).clamp_min(1e-3)
    depth = (depth * (float(target_med) / med)).clamp(0.30, 5.0)
    return depth


def _load_frame_rgb_cpu(dataset, frame_idx: int) -> Optional[np.ndarray]:
    """Non-destructively read RGB uint8 numpy image [H, W, 3] from dataset prefetcher or disk."""
    image_paths = getattr(dataset, "image_paths", None)
    if image_paths is None or frame_idx < 0 or frame_idx >= len(image_paths):
        return None
    prefetch = getattr(dataset, "_prefetch_futures", None)
    if prefetch is not None:
        fut = prefetch.get(frame_idx)  # non-destructive peek (NO .pop())
        if fut is not None:
            try:
                t = fut.result()
                if isinstance(t, torch.Tensor):
                    return t.numpy()
            except Exception:
                pass
    img_bgr = cv2.imread(image_paths[frame_idx], cv2.IMREAD_COLOR)
    if img_bgr is None:
        return None
    return cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)


def _match_and_triangulate_pair(
    gray0: np.ndarray,
    kp0,
    des0,
    img1_rgb: np.ndarray,
    W_det: int,
    H_det: int,
    orb,
    matcher,
    pole_mask: np.ndarray,
):
    if img1_rgb.shape[1] != W_det or img1_rgb.shape[0] != H_det:
        img1_det = cv2.resize(img1_rgb, (W_det, H_det), interpolation=cv2.INTER_AREA)
    else:
        img1_det = img1_rgb
    gray1 = cv2.cvtColor(img1_det, cv2.COLOR_RGB2GRAY)

    kp1, des1 = orb.detectAndCompute(gray1, pole_mask)
    if des1 is None or len(kp1) < 40:
        return None

    raw_matches = matcher.knnMatch(des0, des1, k=2)
    good = []
    for m_pair in raw_matches:
        if len(m_pair) == 2 and m_pair[0].distance < 0.75 * m_pair[1].distance:
            good.append(m_pair[0])
    if len(good) < 40:
        return None

    pts0 = np.array([kp0[m.queryIdx].pt for m in good], dtype=np.float32)
    pts1 = np.array([kp1[m.trainIdx].pt for m in good], dtype=np.float32)

    crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 15, 0.02)
    pts0 = cv2.cornerSubPix(gray0, pts0.reshape(-1, 1, 2), (5, 5), (-1, -1), crit).reshape(-1, 2)
    pts1 = cv2.cornerSubPix(gray1, pts1.reshape(-1, 1, 2), (5, 5), (-1, -1), crit).reshape(-1, 2)

    u0 = _px_to_sphere_rays(pts0, W_det, H_det)
    u1 = _px_to_sphere_rays(pts1, W_det, H_det)

    t_e0 = time.perf_counter()
    res = _estimate_spherical_E_and_triangulate(u0, u1, n_iters=512, thresh_rad=0.008, seed=42)
    e_ms = (time.perf_counter() - t_e0) * 1000.0
    if res is None:
        return None

    R, t, final_inliers, l0, ok, med_parallax_deg = res
    n_inl = int(final_inliers.sum())
    n_tri = int(ok.sum())
    rot_deg = float(np.degrees(np.arccos(np.clip((np.trace(R) - 1.0) * 0.5, -1.0, 1.0))))
    xy_ok = pts0[final_inliers][ok]
    d_ok = l0[ok]
    return {
        "n_matches": len(good),
        "n_inliers": n_inl,
        "n_tri": n_tri,
        "rot_deg": rot_deg,
        "med_parallax_deg": med_parallax_deg,
        "e_ms": e_ms,
        "xy_ok": xy_ok,
        "d_ok": d_ok,
    }


def try_geometric_depth_init(
    dataset,
    cur_frame_idx: int,
    gt_img_gpu: torch.Tensor,
    target_med: float = 1.5,
) -> Tuple[Optional[torch.Tensor], Optional[dict]]:
    """Pure-geometry panoramic two-view triangulation depth initializer (zero neural net, zero GT pose)."""
    t0 = time.perf_counter()
    H, W = int(gt_img_gpu.shape[1]), int(gt_img_gpu.shape[2])
    W_det = min(W, 960)
    H_det = min(H, 480)

    image_paths = getattr(dataset, "image_paths", None)
    if image_paths is None or len(image_paths) <= cur_frame_idx + 8:
        return None, None  # Caller falls back to sphere

    # Build gray0 from gt_img_gpu (already on GPU, zero extra disk read)
    with torch.no_grad():
        img0_det = gt_img_gpu
        if H != H_det or W != W_det:
            img0_det = F.interpolate(
                gt_img_gpu.unsqueeze(0), size=(H_det, W_det), mode="bilinear", align_corners=False
            ).squeeze(0)
        g0_t = (0.299 * img0_det[0] + 0.587 * img0_det[1] + 0.114 * img0_det[2]).clamp(0.0, 1.0)
        gray0 = (g0_t * 255.0).byte().cpu().numpy()

    pole_mask = np.full((H_det, W_det), 255, dtype=np.uint8)
    pole_h = max(1, int(round(H_det * 0.07)))
    pole_mask[:pole_h, :] = 0
    pole_mask[-pole_h:, :] = 0

    t_orb0 = time.perf_counter()
    try:
        cv2.ocl.setUseOpenCL(False)
    except Exception:
        pass
    orb = cv2.ORB_create(nfeatures=2500, fastThreshold=8)
    matcher = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=False)
    kp0, des0 = orb.detectAndCompute(gray0, pole_mask)
    if des0 is None or len(kp0) < 40:
        return None, {"reason": "too_few_kp0"}

    # Try k+8 first; only try k+14 if parallax or triangulated count is weak
    candidates = []
    for offset in (8, 14):
        k = cur_frame_idx + offset
        if k >= len(image_paths):
            continue
        img1_rgb = _load_frame_rgb_cpu(dataset, k)
        if img1_rgb is None:
            continue
        cand = _match_and_triangulate_pair(gray0, kp0, des0, img1_rgb, W_det, H_det, orb, matcher, pole_mask)
        if cand is not None:
            cand["offset"] = offset
            candidates.append(cand)
            if offset == 8 and cand["med_parallax_deg"] >= 2.0 and cand["n_tri"] >= 120:
                break
    orb_total_ms = (time.perf_counter() - t_orb0) * 1000.0

    if not candidates:
        return None, {"reason": "no_valid_pair"}

    best = max(candidates, key=lambda c: c["n_tri"] * min(c["med_parallax_deg"], 4.5))
    if best["n_inliers"] < 40 or best["n_tri"] < 50 or best["med_parallax_deg"] < 1.0:
        return None, {
            "reason": "quality_gate",
            "offset": best["offset"],
            "n_inliers": best["n_inliers"],
            "n_tri": best["n_tri"],
            "med_parallax_deg": best["med_parallax_deg"],
        }

    # Trim [3%, 97%] depth outliers before GPU pull-push
    d_ok = best["d_ok"]
    xy_ok = best["xy_ok"]
    lo, hi = np.percentile(d_ok, [3.0, 97.0])
    keep = (d_ok >= lo) & (d_ok <= hi)
    if int(keep.sum()) < 30:
        keep = np.ones_like(d_ok, dtype=bool)
    d_trim = d_ok[keep]
    xy_trim = xy_ok[keep].copy()
    if W_det != W or H_det != H:
        xy_trim[:, 0] *= float(W) / float(W_det)
        xy_trim[:, 1] *= float(H) / float(H_det)

    t_pp0 = time.perf_counter()
    with torch.no_grad():
        depth_hw = _pull_push_dense_depth_gpu(xy_trim, d_trim, gt_img_gpu, target_med=target_med)
    pp_ms = (time.perf_counter() - t_pp0) * 1000.0
    total_ms = (time.perf_counter() - t0) * 1000.0

    info = {
        "offset": best["offset"],
        "n_matches": best["n_matches"],
        "n_inliers": best["n_inliers"],
        "n_tri": best["n_tri"],
        "n_used": int(keep.sum()),
        "rot_deg": best["rot_deg"],
        "med_parallax_deg": best["med_parallax_deg"],
        "e_ms": best["e_ms"],
        "match_and_e_ms": orb_total_ms,
        "pp_ms": pp_ms,
        "total_ms": total_ms,
    }
    return depth_hw, info
