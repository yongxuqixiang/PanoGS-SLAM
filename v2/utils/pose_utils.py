import numpy as np
import torch


def rt2mat(R, T):
    mat = np.eye(4)
    mat[0:3, 0:3] = R
    mat[0:3, 3] = T
    return mat


def skew_sym_mat(x):
    zero = torch.zeros((), device=x.device, dtype=x.dtype)
    return torch.stack(
        (
            torch.stack((zero, -x[2], x[1])),
            torch.stack((x[2], zero, -x[0])),
            torch.stack((-x[1], x[0], zero)),
        )
    )


def SO3_exp(theta):
    W = skew_sym_mat(theta)
    W2 = W @ W
    angle_sq = (theta * theta).sum()
    angle = torch.sqrt(angle_sq.clamp_min(1e-24))
    small = angle_sq < 1e-10
    A = torch.where(small, 1.0 - angle_sq / 6.0, torch.sin(angle) / angle)
    B = torch.where(small, 0.5 - angle_sq / 24.0, (1.0 - torch.cos(angle)) / angle_sq.clamp_min(1e-24))
    I = torch.eye(3, device=theta.device, dtype=theta.dtype)
    return I + A * W + B * W2


def V(theta):
    W = skew_sym_mat(theta)
    W2 = W @ W
    angle_sq = (theta * theta).sum()
    angle = torch.sqrt(angle_sq.clamp_min(1e-24))
    small = angle_sq < 1e-10
    B = torch.where(small, 0.5 - angle_sq / 24.0, (1.0 - torch.cos(angle)) / angle_sq.clamp_min(1e-24))
    C = torch.where(
        small,
        1.0 / 6.0 - angle_sq / 120.0,
        (angle - torch.sin(angle)) / (angle_sq * angle).clamp_min(1e-36),
    )
    I = torch.eye(3, device=theta.device, dtype=theta.dtype)
    return I + B * W + C * W2


def SE3_exp(tau):
    rho = tau[:3]
    theta = tau[3:]
    R = SO3_exp(theta)
    t = V(theta) @ rho

    T = torch.eye(4, device=tau.device, dtype=tau.dtype)
    T[:3, :3] = R
    T[:3, 3] = t
    return T


def _left_apply_se3_gpu(R, T, rho, theta):
    """Pure GPU branchless SE(3) left-update in double precision with SO(3) projection (zero CPU-GPU sync)."""
    orig_dtype = R.dtype
    R64 = R.to(dtype=torch.float64)
    T64 = T.to(dtype=torch.float64)
    rho64 = rho.to(dtype=torch.float64)
    th64 = theta.to(dtype=torch.float64)

    W = skew_sym_mat(th64)
    W2 = W @ W
    angle_sq = (th64 * th64).sum()
    angle = torch.sqrt(angle_sq.clamp_min(1e-30))
    small = angle_sq < 1e-8

    A = torch.where(small, 1.0 - angle_sq / 6.0, torch.sin(angle) / angle)
    sh = torch.sin(0.5 * angle)
    B = torch.where(small, 0.5 - angle_sq / 24.0, (2.0 * sh * sh) / angle_sq.clamp_min(1e-30))
    C = torch.where(
        small,
        1.0 / 6.0 - angle_sq / 120.0,
        (angle - torch.sin(angle)) / (angle_sq * angle).clamp_min(1e-45),
    )
    I = torch.eye(3, device=R.device, dtype=torch.float64)
    R_delta = I + A * W + B * W2
    V_mat = I + B * W + C * W2
    t_delta = V_mat @ rho64

    new_R = R_delta @ R64
    # Gram-Schmidt projection onto exact SO(3)
    r0 = new_R[0] / torch.linalg.vector_norm(new_R[0]).clamp_min(1e-12)
    r1 = new_R[1] - torch.dot(new_R[1], r0) * r0
    r1 = r1 / torch.linalg.vector_norm(r1).clamp_min(1e-12)
    r2 = torch.linalg.cross(r0, r1)
    new_R = torch.stack((r0, r1, r2), dim=0)

    new_T = R_delta @ T64 + t_delta
    return new_R.to(dtype=orig_dtype), new_T.to(dtype=orig_dtype)


def update_pose(camera, converged_threshold=1e-5, check_converged=False):
    """Zero-sync GPU SE(3) pose update."""
    with torch.no_grad():
        rho = camera.cam_trans_delta.detach()
        theta = camera.cam_rot_delta.detach()
        new_R, new_T = _left_apply_se3_gpu(camera.R, camera.T, rho, theta)
        camera.update_RT(new_R, new_T)

        converged = False
        if check_converged:
            tau_norm_sq = float((rho * rho).sum().item() + (theta * theta).sum().item())
            converged = tau_norm_sq < (converged_threshold * converged_threshold)

        camera.cam_rot_delta.data.zero_()
        camera.cam_trans_delta.data.zero_()
    return converged
