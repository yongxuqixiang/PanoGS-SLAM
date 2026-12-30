import math
import random
import time
import numpy as np
from datetime import datetime
import os
import torch
import torch.multiprocessing as mp
from tqdm import tqdm


def _get_max_log_aniso() -> float:
    s = os.environ.get("PANOGS_MAX_ANISO", "")
    if not s:
        return 0.0
    try:
        r = float(s)
    except ValueError:
        return 0.0
    return math.log(r) if r > 1.0 else 0.0


def project_max_log_aniso_inplace(scaling_raw: torch.Tensor, max_log_aniso: float) -> None:
    """Volume-preserving log-scale anisotropy projection: caps exp(max - min) <= exp(max_log_aniso)."""
    if max_log_aniso <= 0.0 or scaling_raw.numel() == 0:
        return
    with torch.no_grad():
        umax = scaling_raw.max(dim=1, keepdim=True).values
        umin = scaling_raw.min(dim=1, keepdim=True).values
        spread = umax - umin
        over = spread > max_log_aniso
        if torch.any(over):
            umean = scaling_raw.mean(dim=1, keepdim=True)
            shrink = torch.where(over, max_log_aniso / spread.clamp_min(1e-8), torch.ones_like(spread))
            scaling_raw.copy_(umean + shrink * (scaling_raw - umean))


def project_surfel_scale_inplace(
    scaling_raw: torch.Tensor, max_log_elong: float, max_log_flat: float
) -> None:
    """Anti-needle surfel projection: caps s_max/s_mid <= exp(max_log_elong) and s_mid/s_min <= exp(max_log_flat)."""
    if scaling_raw.numel() == 0 or (max_log_elong <= 0.0 and max_log_flat <= 0.0):
        return
    with torch.no_grad():
        vals, idx = torch.sort(scaling_raw, dim=1) # [P, 3]: min, mid, max
        v_min, v_mid, v_max = vals[:, 0].clone(), vals[:, 1].clone(), vals[:, 2].clone()
        changed = False
        if max_log_elong > 0.0:
            over_e = (v_max - v_mid) > max_log_elong
            if torch.any(over_e):
                avg = 0.5 * (v_max + v_mid)
                v_max = torch.where(over_e, avg + 0.5 * max_log_elong, v_max)
                v_mid = torch.where(over_e, avg - 0.5 * max_log_elong, v_mid)
                changed = True
        if max_log_flat > 0.0:
            over_f = (v_mid - v_min) > max_log_flat
            if torch.any(over_f):
                v_min = torch.where(over_f, v_mid - max_log_flat, v_min)
                changed = True
        if changed:
            out = torch.stack([v_min, v_mid, v_max], dim=1)
            scaling_raw.scatter_(1, idx, out)


def _get_surfel_env():
    enabled = os.environ.get("PANOGS_SURFEL_REG", "0") == "1"
    elong = float(os.environ.get("PANOGS_MAX_ELONG", "2.2"))
    flat = float(os.environ.get("PANOGS_MAX_FLAT", "6.0"))
    return enabled, (math.log(elong) if elong > 1.0 else 0.0), (math.log(flat) if flat > 1.0 else 0.0)


def _surfel_scale_loss(scaling: torch.Tensor, max_elong_pen: float = 1.35, min_flat_pen: float = 0.45, extent: float = 0.0):
    s_sorted, _ = torch.sort(scaling, dim=1)
    elong = torch.relu(s_sorted[:, 2] / (s_sorted[:, 1] + 1e-6) - max_elong_pen)
    thick = torch.relu(s_sorted[:, 0] - min_flat_pen * s_sorted[:, 1])
    loss = 0.05 * elong.mean() + 0.20 * thick.mean()
    if extent > 0.0:
        huge = torch.relu(s_sorted[:, 2] - 0.15 * extent)
        loss = loss + 0.50 * huge.mean()
    return loss

from gaussian_splatting.gaussian_renderer import render
from gaussian_splatting.utils.loss_utils import l1_loss, ssim
from utils.logging_utils import Log
from utils.eval_utils import save_gaussians
from utils.multiprocessing_utils import clone_obj
from utils.pose_utils import update_pose
from utils.refinement_gate import RefinementGate
from utils.slam_utils import get_loss_mapping, get_lat_weight

def finite_difference_grad(param, loss_fn, eps=1e-3):
    """
    Numerical gradient via simple finite differences.
    param: parameter to optimize (tensor with grad)
    loss_fn: callable returning a scalar loss (no args)
    eps: perturbation magnitude
    """
    grad = torch.zeros_like(param)

    flat_param = param.view(-1)
    for idx in range(flat_param.numel()):
        old_val = flat_param[idx].item()

        # f(x + eps)
        flat_param[idx] = old_val + eps
        loss_pos = loss_fn(flat_param).item()
        # f(x - eps)
        flat_param[idx] = old_val - eps
        loss_neg = loss_fn(flat_param).item()

        # Numerical gradient
        grad.view(-1)[idx] = (loss_pos - loss_neg) / (2 * eps)

        # Restore the original value
        flat_param[idx] = old_val

    return grad

class BackEnd(mp.Process):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.gaussians = None
        self.pipeline_params = None
        self.opt_params = None
        self.background = None
        self.cameras_extent = None
        self.frontend_queue = None
        self.backend_queue = None
        self.shutdown_ack = None
        self.live_mode = False

        self.pause = False
        self.device = "cuda"
        self.dtype = torch.float32
        self.monocular = config["Training"]["monocular"]
        self.iteration_count = 0
        self.last_sent = 0
        self.occ_aware_visibility = {}
        self.viewpoints = {}
        self.current_window = []
        self.initialized = not self.monocular
        self.keyframe_optimizers = None

    def set_hyperparams(self):
        self.save_results = self.config["Results"]["save_results"]
        self.save_dir = self.config["Results"]["save_dir"]
        self.init_itr_num = self.config["Training"]["init_itr_num"]
        self.init_gaussian_update = self.config["Training"]["init_gaussian_update"]
        self.init_gaussian_reset = self.config["Training"]["init_gaussian_reset"]
        self.init_gaussian_th = self.config["Training"]["init_gaussian_th"]
        self.init_gaussian_extent = (
            self.cameras_extent * self.config["Training"]["init_gaussian_extent"]
        )
        self.mapping_itr_num = self.config["Training"]["mapping_itr_num"]
        self.gaussian_update_every = self.config["Training"]["gaussian_update_every"]
        self.gaussian_update_offset = self.config["Training"]["gaussian_update_offset"]
        self.gaussian_th = self.config["Training"]["gaussian_th"]
        self.gaussian_extent = (
            self.cameras_extent * self.config["Training"]["gaussian_extent"]
        )
        self.gaussian_reset = self.config["Training"]["gaussian_reset"]
        self.size_threshold = self.config["Training"]["size_threshold"]
        self.window_size = self.config["Training"]["window_size"]
        self.single_thread = (
            self.config["Dataset"]["single_thread"]
            if "single_thread" in self.config["Dataset"]
            else False
        )

    def add_next_kf(self, frame_idx, viewpoint, init=False, scale=2.0, depth_map=None, last_render_opacity=None):
        self.gaussians.extend_from_pcd_seq(
            viewpoint, kf_id=frame_idx, init=init, scale=scale, depthmap=depth_map, last_render_opacity=last_render_opacity
        )

    def reset(self):
        self.iteration_count = 0
        self.occ_aware_visibility = {}
        self.viewpoints = {}
        self.current_window = []
        self.initialized = not self.monocular
        self.keyframe_optimizers = None

        # remove all gaussians
        self.gaussians.prune_points(self.gaussians.unique_kfIDs >= 0)
        # remove everything from the queues
        while not self.backend_queue.empty():
            self.backend_queue.get()

    def _use_fast_mv_mapping(self):
        return (
            os.environ.get("PANOGS_FAST_ENGINE") == "1"
            and os.environ.get("PANOGS_FAST_MV_MAP", "1") == "1"
            and self.monocular
            and self.gaussians.active_sh_degree == 0
            and not self.gaussians.isotropic
            and float(self.config["Training"].get("rgb_boundary_threshold", -0.05)) < 0.0
        )

    def _get_gaussian_adam_buffers(self, advance_step=True):
        opt = self.gaussians.optimizer
        lrs = {}
        ms = {}
        vs = {}
        step_val = 1
        for group in opt.param_groups:
            name = group["name"]
            p = group["params"][0]
            lrs[name] = float(group["lr"])
            st = opt.state.get(p, None)
            if st is None or "exp_avg" not in st:
                st = {
                    "step": torch.tensor(0.0),
                    "exp_avg": torch.zeros_like(p, memory_format=torch.preserve_format),
                    "exp_avg_sq": torch.zeros_like(p, memory_format=torch.preserve_format),
                }
                opt.state[p] = st
            if advance_step:
                st["step"] = st["step"] + 1.0
            if name == "xyz":
                step_val = max(1, int(st["step"].item()))
            ms[name] = st["exp_avg"]
            vs[name] = st["exp_avg_sq"]
        return lrs, ms, vs, step_val

    @staticmethod
    def _reset_kf_adam_state(viewpoint):
        if getattr(viewpoint, "_kf_adam_m", None) is None:
            viewpoint._kf_adam_m = torch.zeros(8, dtype=torch.float32, device="cuda")
            viewpoint._kf_adam_v = torch.zeros(8, dtype=torch.float32, device="cuda")
            viewpoint._kf_adam_step = torch.zeros(1, dtype=torch.int32, device="cuda")
        else:
            viewpoint._kf_adam_m.zero_()
            viewpoint._kf_adam_v.zero_()
            viewpoint._kf_adam_step.zero_()

    @staticmethod
    def _ensure_kf_adam_state(viewpoint):
        if getattr(viewpoint, "_kf_adam_m", None) is None:
            viewpoint._kf_adam_m = torch.zeros(8, dtype=torch.float32, device="cuda")
            viewpoint._kf_adam_v = torch.zeros(8, dtype=torch.float32, device="cuda")
            viewpoint._kf_adam_step = torch.zeros(1, dtype=torch.int32, device="cuda")

    @staticmethod
    def _get_map_image(viewpoint, scale_div=1):
        img = viewpoint.original_image
        if not img.is_cuda:
            img = img.cuda()
            viewpoint.original_image = img
        if scale_div <= 1 or (img.shape[2] // scale_div) < 320:
            return img.contiguous()
        cache_attr = f"_map_img_div{scale_div}"
        cached = getattr(viewpoint, cache_attr, None)
        if cached is None:
            if scale_div == 2:
                # 2x stride (4K -> 2K) stays above Nyquist and matches exact rasterizer pixf=(2x,2y) with 0.0px shift!
                cached = img[:, ::2, ::2].contiguous()
            else:
                # 4x+ downsampling uses anti-aliased area filter to avoid high-frequency aliasing
                _, H, W = img.shape
                cached = torch.nn.functional.interpolate(
                    img.unsqueeze(0),
                    size=(H // scale_div, W // scale_div),
                    mode="area",
                ).squeeze(0).contiguous()
            setattr(viewpoint, cache_attr, cached)
        return cached

    def initialize_map(self, cur_frame_idx, viewpoint):
        if self._use_fast_mv_mapping() and viewpoint.mask is None:
            from odgs_gaussian_rasterization import _C
            init_div = int(os.environ.get("PANOGS_INIT_SCALE_DIV", os.environ.get("PANOGS_MAP_SCALE_DIV", "1")))
            gt_full = self._get_map_image(viewpoint, 1)
            gt_init = self._get_map_image(viewpoint, init_div)
            lat_full = get_lat_weight(gt_full.shape[1], gt_full.device, torch.float32).view(-1).contiguous()
            lat_init = get_lat_weight(gt_init.shape[1], gt_init.device, torch.float32).view(-1).contiguous()
            Rs = viewpoint.R.detach().contiguous().unsqueeze(0)
            Ts = viewpoint.T.detach().contiguous().unsqueeze(0)
            ea = torch.zeros(1, dtype=torch.float32, device="cuda")
            eb = torch.zeros(1, dtype=torch.float32, device="cuda")
            kf_m = torch.zeros((1, 8), dtype=torch.float32, device="cuda")
            kf_v = torch.zeros((1, 8), dtype=torch.float32, device="cuda")
            kf_st = torch.zeros(1, dtype=torch.int32, device="cuda")
            zero_mask = torch.zeros(1, dtype=torch.int32, device="cuda")
            init_tile_prob = float(os.environ.get("PANOGS_INIT_TILE_PROB", os.environ.get("PANOGS_MAP_TILE_PROB", "1.0")))
            init_4k_polish = int(os.environ.get("PANOGS_INIT_4K_POLISH", "0"))
            init_iters = int(os.environ.get("PANOGS_INIT_ITERS", str(self.init_itr_num)))
            n_touched_win = None
            with torch.no_grad():
                for mapping_iteration in range(init_iters):
                    self.iteration_count += 1
                    lrs, ms, vs, adam_step = self._get_gaussian_adam_buffers(advance_step=True)
                    use_full = (init_4k_polish > 0 and mapping_iteration >= init_iters - init_4k_polish)
                    cur_gt = gt_full if use_full else gt_init
                    cur_lat = lat_full if use_full else lat_init
                    is_last = (mapping_iteration == (init_iters - 1))
                    prob = 1.0 if is_last else init_tile_prob
                    n_touched_win, _vis_any = _C.fast_multiview_mapping_step(
                        self.gaussians._xyz,
                        self.gaussians._features_dc,
                        self.gaussians._opacity,
                        self.gaussians._scaling,
                        self.gaussians._rotation,
                        ms["xyz"], vs["xyz"],
                        ms["f_dc"], vs["f_dc"],
                        ms["opacity"], vs["opacity"],
                        ms["scaling"], vs["scaling"],
                        ms["rotation"], vs["rotation"],
                        self.gaussians.max_radii2D,
                        self.gaussians.xyz_gradient_accum,
                        self.gaussians.denom,
                        adam_step,
                        lrs["xyz"], lrs["f_dc"], lrs["opacity"], lrs["scaling"], lrs["rotation"],
                        0.0,
                        [cur_gt],
                        cur_lat,
                        self.background,
                        Rs, Ts, ea, eb, kf_m, kf_v, kf_st,
                        zero_mask, zero_mask,
                        0.0, 0.0, 0.0,
                        1,
                        True,
                        False,
                        prob,
                        (self.iteration_count * 2654435761) & 0xFFFFFFFF,
                        is_last,
                    )
                    if mapping_iteration % self.init_gaussian_update == 0:
                        self.gaussians.densify_and_prune(
                            self.opt_params.densify_grad_threshold,
                            self.init_gaussian_th,
                            self.init_gaussian_extent,
                            None,
                        )
                    if self.iteration_count == self.init_gaussian_reset or (
                        self.iteration_count == self.opt_params.densify_from_iter
                    ):
                        self.gaussians.reset_opacity()
            # Ensure occ_aware_visibility matches final P after any densify_and_prune
            if n_touched_win is None or n_touched_win.numel() == 0 or n_touched_win.shape[1] != self.gaussians._xyz.shape[0]:
                with torch.no_grad():
                    render_pkg = render(viewpoint, self.gaussians, self.pipeline_params, self.background)
                self.occ_aware_visibility[cur_frame_idx] = (render_pkg["n_touched"] > 0).long()
                return render_pkg
            self.occ_aware_visibility[cur_frame_idx] = (n_touched_win[0] > 0).long()
            return None

        for mapping_iteration in range(self.init_itr_num):
            self.iteration_count += 1
            render_pkg = render(
                viewpoint, self.gaussians, self.pipeline_params, self.background
            )
            (
                image,
                viewspace_point_tensor,
                visibility_filter,
                radii,
                depth,
                opacity,
                n_touched,
            ) = (
                render_pkg["render"],
                render_pkg["viewspace_points"],
                render_pkg["visibility_filter"],
                render_pkg["radii"],
                render_pkg["depth"],
                render_pkg["opacity"],
                render_pkg["n_touched"],
            )
            loss_init = get_loss_mapping(
                self.config, image, depth, viewpoint, opacity, initialization=True
            )
            # print(f"Iteration: {self.iteration_count}, loss_init: {loss_init}, pts: {self.gaussians._xyz.shape[0]}")
            

            loss_init.backward()


            with torch.no_grad():
                self.gaussians.max_radii2D[visibility_filter] = torch.max(
                    self.gaussians.max_radii2D[visibility_filter],
                    radii[visibility_filter],
                )
                self.gaussians.add_densification_stats(
                    viewspace_point_tensor, visibility_filter
                )
                if mapping_iteration % self.init_gaussian_update == 0:
                    self.gaussians.densify_and_prune(
                        self.opt_params.densify_grad_threshold,
                        self.init_gaussian_th,
                        self.init_gaussian_extent,
                        None,
                    )

                if self.iteration_count == self.init_gaussian_reset or (
                    self.iteration_count == self.opt_params.densify_from_iter
                ):
                    self.gaussians.reset_opacity()

                self.gaussians.optimizer.step()
                surfel_on, log_el, log_fl = _get_surfel_env()
                if surfel_on:
                    project_surfel_scale_inplace(self.gaussians._scaling.data, log_el, log_fl)
                else:
                    project_max_log_aniso_inplace(self.gaussians._scaling.data, _get_max_log_aniso())
                self.gaussians.optimizer.zero_grad(set_to_none=True)

        self.occ_aware_visibility[cur_frame_idx] = (n_touched > 0).long()
        # Log("Initialized map and saving ptl")
        # self.gaussians.save_ply("myresult/init.ply")
        # Log("Save initialized render iamge")

        with torch.no_grad():
            render_pkg = render(
                viewpoint, self.gaussians, self.pipeline_params, self.background
            )
        return render_pkg

    def _can_use_fast_mv_mapping(self, current_window):
        if not self._use_fast_mv_mapping():
            return False
        n_other = max(0, len(self.viewpoints) - len(current_window))
        if len(current_window) + min(2, n_other) > 15:
            return False
        return all(v.mask is None for v in self.viewpoints.values())

    def map(self, current_window, prune=False, iters=1, frames_to_optimize=None, prune_last=False, coarse_ratio=0.0):
        if len(current_window) == 0:
            return

        viewpoint_stack = [self.viewpoints[kf_idx] for kf_idx in current_window]
        random_viewpoint_stack = []
        if frames_to_optimize is None:
            frames_to_optimize = self.config["Training"]["pose_window"]

        current_window_set = set(current_window)
        for cam_idx, viewpoint in self.viewpoints.items():
            if cam_idx in current_window_set:
                continue
            random_viewpoint_stack.append(viewpoint)

        if self._can_use_fast_mv_mapping(current_window):
            return self._map_fast_multiview(
                current_window, viewpoint_stack, random_viewpoint_stack,
                frames_to_optimize, prune=prune, iters=iters,
                prune_last=prune_last, coarse_ratio=coarse_ratio,
            )

        for _ in range(iters):
            self.iteration_count += 1
            self.last_sent += 1

            loss_mapping = 0
            viewspace_point_tensor_acm = []
            visibility_filter_acm = []
            radii_acm = []
            n_touched_acm = []

            keyframes_opt = []
            
            for cam_idx in range(len(current_window)):
                viewpoint = viewpoint_stack[cam_idx]
                keyframes_opt.append(viewpoint)
                render_pkg = render(
                    viewpoint, self.gaussians, self.pipeline_params, self.background
                )
                (
                    image,
                    viewspace_point_tensor,
                    visibility_filter,
                    radii,
                    depth,
                    opacity,
                    n_touched,
                ) = (
                    render_pkg["render"],
                    render_pkg["viewspace_points"],
                    render_pkg["visibility_filter"],
                    render_pkg["radii"],
                    render_pkg["depth"],
                    render_pkg["opacity"],
                    render_pkg["n_touched"],
                )

                loss_mapping += get_loss_mapping(
                    self.config, image, depth, viewpoint, opacity
                )
                viewspace_point_tensor_acm.append(viewspace_point_tensor)
                visibility_filter_acm.append(visibility_filter)
                radii_acm.append(radii)
                n_touched_acm.append(n_touched)

            for cam_idx in torch.randperm(len(random_viewpoint_stack))[:2]:
                viewpoint = random_viewpoint_stack[cam_idx]
                render_pkg = render(
                    viewpoint, self.gaussians, self.pipeline_params, self.background
                )
                (
                    image,
                    viewspace_point_tensor,
                    visibility_filter,
                    radii,
                    depth,
                    opacity,
                    n_touched,
                ) = (
                    render_pkg["render"],
                    render_pkg["viewspace_points"],
                    render_pkg["visibility_filter"],
                    render_pkg["radii"],
                    render_pkg["depth"],
                    render_pkg["opacity"],
                    render_pkg["n_touched"],
                )
                loss_mapping = loss_mapping + get_loss_mapping(
                    self.config, image, depth, viewpoint, opacity
                ) * 1.0
                viewspace_point_tensor_acm.append(viewspace_point_tensor)
                visibility_filter_acm.append(visibility_filter)
                radii_acm.append(radii)
            
            scaling = self.gaussians.get_scaling
            surfel_on, _, _ = _get_surfel_env()
            if surfel_on:
                loss_mapping += _surfel_scale_loss(scaling)
            else:
                isotropic_loss = torch.abs(scaling - scaling.mean(dim=1).view(-1, 1))
                loss_mapping += 10 * isotropic_loss.mean()

            loss_mapping.backward()
            gaussian_split = False
            # Deinsifying / Pruning Gaussians
            with torch.no_grad():
                # if self.iteration_count % 10 == 0:
                    
                #     grad_trans = 0
                #     grad_rot = 0
                #     for viewpoint in viewpoint_stack:
                #         grad_trans += viewpoint.cam_trans_delta.grad.norm().item()
                #         grad_rot += viewpoint.cam_rot_delta.grad.norm().item()

                    # print(f"Iteration: {self.iteration_count}, loss: {loss_mapping:.4f}, pts: {self.gaussians._xyz.shape[0]}, "
                #     f"trans: ({grad_trans:.2f}), "
                #     f"rot: ({grad_rot:.2f})")
                    # print(viewpoint_stack[0].T)

                # Save results every 1000 iterations
                # if self.iteration_count % 1000 == 0:
                    # save_gaussians(
                    #                 self.gaussians, self.save_dir, self.iteration_count
                    #             )
                    
                    # save_dir = os.path.join("myresult", f"map_iter_{self.iteration_count}")
                    # os.makedirs(save_dir, exist_ok=True)

                    # Log(f"Start saving render images at iteration {self.iteration_count}...")
                    # Keyframe renders
                    # for cam_idx in range(len(current_window)): 
                    #     try:
                    #         viewpoint = viewpoint_stack[cam_idx]
                    #         render_pkg = render(viewpoint, self.gaussians, self.pipeline_params, self.background)

                    #         image = render_pkg["render"]
                    #         image_np = image.detach().cpu().numpy()
                    #         image_np = np.transpose(image_np, (1, 2, 0))  # (C, H, W) -> (H, W, C)
                    #         image_uint8 = (np.clip(image_np, 0, 1) * 255).astype(np.uint8)

                    #         save_path = os.path.join(save_dir, f"view_{cam_idx}.png")
                    #         Image.fromarray(image_uint8).save(save_path)

                    #         Log(f"Saved render image {cam_idx} to {save_path}")
                    #     except Exception as e:
                    #         Log(f"[Error] Failed to save render image {cam_idx} at iteration {self.iteration_count}: {e}")
                    # # Random-view renders
                    # for cam_idx in torch.randperm(len(random_viewpoint_stack))[:2]:
                    #     viewpoint = random_viewpoint_stack[cam_idx]
                    #     render_pkg = render(
                    #         viewpoint, self.gaussians, self.pipeline_params, self.background
                    #     )
                    #     image = render_pkg["render"]
                    #     image_np = image.detach().cpu().numpy()
                    #     image_np = np.transpose(image_np, (1, 2, 0))  # (C, H, W) -> (H, W, C)
                    #     image_uint8 = (np.clip(image_np, 0, 1) * 255).astype(np.uint8)

                    #     save_path = os.path.join(save_dir, f"random_view_{cam_idx}.png")
                    #     Image.fromarray(image_uint8).save(save_path)

                    #     Log(f"Saved render image {cam_idx} to {save_path}")
                        
                    # Log(f"Finished saving render images for iteration {self.iteration_count}")

                self.occ_aware_visibility = {}
                for idx in range((len(current_window))):
                    kf_idx = current_window[idx]
                    n_touched = n_touched_acm[idx]
                    self.occ_aware_visibility[kf_idx] = (n_touched > 0).long()

                # compute the visibility of the gaussians
                # Only prune on the last iteration and when we have full window
                if prune:
                    if len(current_window) == self.config["Training"]["window_size"]:
                        prune_mode = self.config["Training"]["prune_mode"]
                        prune_coviz = 2
                        if not self.initialized:
                            prune_coviz = int(os.environ.get("PANOGS_INIT_PRUNE_COVIZ", "1"))
                        
                        self.gaussians.n_obs.fill_(0)
                        for window_idx, visibility in self.occ_aware_visibility.items():
                            self.gaussians.n_obs += visibility.to(device=self.gaussians.n_obs.device, dtype=torch.int32)
                        to_prune = None
                        if prune_mode == "odometry":
                            to_prune = self.gaussians.n_obs < 3
                            # make sure we don't split the gaussians, break here.
                        if prune_mode == "slam":
                            # only prune keyframes which are relatively new
                            sorted_window = sorted(current_window, reverse=True)
                            mask = self.gaussians.unique_kfIDs >= sorted_window[2]
                            if not self.initialized:
                                mask = self.gaussians.unique_kfIDs >= 0
                            to_prune = torch.logical_and(
                                self.gaussians.n_obs <= prune_coviz, mask
                            )
                            if self.initialized and os.environ.get("PANOGS_LOCAL_OCC_PRUNE", "1") == "1":
                                if (
                                    len(sorted_window) >= 5
                                    and sorted_window[4] > 0
                                    and (sorted_window[0] - sorted_window[4]) <= 40
                                ):
                                    local_mask = (self.gaussians.unique_kfIDs >= sorted_window[4]) & (
                                        self.gaussians.unique_kfIDs < sorted_window[2]
                                    )
                                    to_prune = to_prune | (local_mask & (self.gaussians.n_obs <= 1))
                                if len(self.viewpoints) == self.window_size + 4:
                                    start_kf_id = self.config["Dataset"].get("start_frame", 0)
                                    to_prune = to_prune | (
                                        (self.gaussians.unique_kfIDs == start_kf_id)
                                        & (self.gaussians.n_obs == 0)
                                    )
                        if to_prune is not None and self.monocular:
                            self.gaussians.prune_points(to_prune)
                            keep_mask = ~to_prune
                            for idx in range((len(current_window))):
                                current_idx = current_window[idx]
                                self.occ_aware_visibility[current_idx] = (
                                    self.occ_aware_visibility[current_idx][keep_mask]
                                )
                        if not self.initialized:
                            self.initialized = True
                            Log("Initialized SLAM")
                        # # make sure we don't split the gaussians, break here.
                    return False

                for idx in range(len(viewspace_point_tensor_acm)):
                    self.gaussians.max_radii2D[visibility_filter_acm[idx]] = torch.max(
                        self.gaussians.max_radii2D[visibility_filter_acm[idx]],
                        radii_acm[idx][visibility_filter_acm[idx]],
                    )
                    self.gaussians.add_densification_stats(
                        viewspace_point_tensor_acm[idx], visibility_filter_acm[idx]
                    )


                # update gaussians
                update_gaussian = (
                    self.iteration_count % self.gaussian_update_every
                    == self.gaussian_update_offset
                )
                if update_gaussian:
                    self.gaussians.densify_and_prune(
                        self.opt_params.densify_grad_threshold,
                        self.gaussian_th,
                        self.gaussian_extent,
                        self.size_threshold,
                    )
                    gaussian_split = True

                ## Opacity reset
                if (self.iteration_count % self.gaussian_reset) == 0 and (
                    not update_gaussian
                ):
                    Log("Resetting the opacity of non-visible Gaussians")
                    self.gaussians.reset_opacity_nonvisible(visibility_filter_acm)
                    gaussian_split = True

                
                # Pure-GPU adaptive gradient clipping (eliminates loss_mapping.item() CPU-GPU sync!)
                max_norm_t = torch.clamp(loss_mapping.detach() * 100.0, min=1.0)
                for grads_group in (
                    [v.cam_trans_delta.grad for v in viewpoint_stack if v.cam_trans_delta.grad is not None],
                    [v.cam_rot_delta.grad for v in viewpoint_stack if v.cam_rot_delta.grad is not None],
                ):
                    if grads_group:
                        sq_sum = sum((g * g).sum() for g in grads_group)
                        total_norm = torch.sqrt(sq_sum)
                        clip_coef = torch.clamp(max_norm_t / (total_norm + 1e-6), max=1.0)
                        for g in grads_group:
                            g.mul_(clip_coef)

                self.gaussians.optimizer.step()
                surfel_on, log_el, log_fl = _get_surfel_env()
                if surfel_on:
                    project_surfel_scale_inplace(self.gaussians._scaling.data, log_el, log_fl)
                else:
                    project_max_log_aniso_inplace(self.gaussians._scaling.data, _get_max_log_aniso())
                self.gaussians.optimizer.zero_grad(set_to_none=True)
                self.gaussians.update_learning_rate(self.iteration_count)
                self.keyframe_optimizers.step()
                self.keyframe_optimizers.zero_grad(set_to_none=True)
                # Pose update
                for cam_idx in range(min(frames_to_optimize, len(current_window))):
                    viewpoint = viewpoint_stack[cam_idx]
                    if viewpoint.uid == 0:
                        continue
                    update_pose(viewpoint)
                

                # [DEBUG-2] print optimized poses
                # if len(viewpoint_stack) > 0:
                #     vp_to_check = viewpoint_stack[0]
                #     print(f"[BACKEND-POST-OPT] KF_ID={vp_to_check.uid}, Iter={self.iteration_count}, T_after_opt={vp_to_check.T.detach().cpu().numpy().flatten()}")

        return gaussian_split

    def _update_vis_and_prune(self, current_window, n_touched_win):
        n_win = len(current_window)
        self.occ_aware_visibility = {}
        for idx in range(n_win):
            kf_idx = current_window[idx]
            self.occ_aware_visibility[kf_idx] = (n_touched_win[idx] > 0).long()
        if len(current_window) == self.config["Training"]["window_size"]:
            prune_mode = self.config["Training"]["prune_mode"]
            prune_coviz = 2
            if not self.initialized:
                prune_coviz = int(os.environ.get("PANOGS_INIT_PRUNE_COVIZ", "1"))
            self.gaussians.n_obs.fill_(0)
            for window_idx, visibility in self.occ_aware_visibility.items():
                self.gaussians.n_obs += visibility.to(device=self.gaussians.n_obs.device, dtype=torch.int32)
            to_prune = None
            if prune_mode == "odometry":
                to_prune = self.gaussians.n_obs < 3
            if prune_mode == "slam":
                sorted_window = sorted(current_window, reverse=True)
                mask = self.gaussians.unique_kfIDs >= sorted_window[2]
                if not self.initialized:
                    mask = self.gaussians.unique_kfIDs >= 0
                to_prune = torch.logical_and(
                    self.gaussians.n_obs <= prune_coviz, mask
                )
                if self.initialized and os.environ.get("PANOGS_LOCAL_OCC_PRUNE", "1") == "1":
                    if (
                        len(sorted_window) >= 5
                        and sorted_window[4] > 0
                        and (sorted_window[0] - sorted_window[4]) <= 40
                    ):
                        local_mask = (self.gaussians.unique_kfIDs >= sorted_window[4]) & (
                            self.gaussians.unique_kfIDs < sorted_window[2]
                        )
                        to_prune = to_prune | (local_mask & (self.gaussians.n_obs <= 1))
                    if len(self.viewpoints) == self.window_size + 4:
                        start_kf_id = self.config["Dataset"].get("start_frame", 0)
                        to_prune = to_prune | (
                            (self.gaussians.unique_kfIDs == start_kf_id)
                            & (self.gaussians.n_obs == 0)
                        )
            if to_prune is not None and self.monocular:
                self.gaussians.prune_points(to_prune)
                keep_mask = ~to_prune
                for idx in range(n_win):
                    current_idx = current_window[idx]
                    self.occ_aware_visibility[current_idx] = (
                        self.occ_aware_visibility[current_idx][keep_mask]
                    )
            if not self.initialized:
                self.initialized = True
                Log("Initialized SLAM")

    def _map_fast_multiview(
        self, current_window, viewpoint_stack, random_viewpoint_stack,
        frames_to_optimize, prune=False, iters=1, prune_last=False, coarse_ratio=0.0,
    ):
        from odgs_gaussian_rasterization import _C

        n_win = len(current_window)
        anchor_uid = self.config["Dataset"].get("start_frame", 0)
        pose_lr_scale = float(os.environ.get("PANOGS_MAP_POSE_LR_SCALE", "0.5"))
        lr_rot = float(self.config["Training"]["lr"]["cam_rot_delta"]) * pose_lr_scale
        lr_trans = float(self.config["Training"]["lr"]["cam_trans_delta"]) * pose_lr_scale
        lr_exp = 0.01
        tile_prob_default = os.environ.get("PANOGS_MAP_TILE_PROB", "1.0")
        if self.initialized:
            tile_prob = float(os.environ.get("PANOGS_STEADY_TILE_PROB", tile_prob_default))
        else:
            tile_prob = float(os.environ.get("PANOGS_INIT_KF_TILE_PROB", tile_prob_default))
        map_div = int(os.environ.get("PANOGS_MAP_SCALE_DIV", "1"))
        prune_div = int(os.environ.get("PANOGS_PRUNE_SCALE_DIV", "0"))
        polish_4k = int(os.environ.get("PANOGS_MAP_4K_POLISH", "0"))
        view_chunk = int(os.environ.get("PANOGS_MAP_VIEW_CHUNK", "2" if self.initialized else "0"))
        active_views_cap = int(os.environ.get("PANOGS_MAP_ACTIVE_VIEWS", "0")) if (self.initialized and not prune) else 0
        yield_for_fe = os.environ.get("PANOGS_BACKEND_YIELD_FE", "1" if os.environ.get("PANOGS_FAST_ENGINE") == "1" else "0") == "1"
        yield_chunk_ms = float(os.environ.get("PANOGS_BE_CHUNK_YIELD_MS", "0.0"))
        busy_evt = getattr(self, "frontend_busy_event", None)
        gaussian_split = False

        # Sub-window active views option: keep newest k active KFs + 2 random views from older window/history!
        if active_views_cap > 2 and active_views_cap < n_win + min(2, len(random_viewpoint_stack)):
            n_keep = min(n_win, max(2, active_views_cap - 2))
            active_vp_stack = list(viewpoint_stack[:n_keep])
            extra_rand_pool = list(viewpoint_stack[n_keep:]) + list(random_viewpoint_stack)
            n_rand_draw = min(active_views_cap - n_keep, len(extra_rand_pool))
        else:
            n_keep = n_win
            active_vp_stack = list(viewpoint_stack)
            extra_rand_pool = list(random_viewpoint_stack)
            n_rand_draw = min(2, len(extra_rand_pool))

        # Ensure all window images are contiguous CUDA tensors once
        for v in active_vp_stack:
            self._get_map_image(v, 1)
            if map_div > 1:
                self._get_map_image(v, map_div)
            self._ensure_kf_adam_state(v)

        # Persistent GPU WindowState across the entire iters loop (eliminates per-iter stack/copy churn!)
        win_Rs = torch.stack([v.R.detach() for v in active_vp_stack], dim=0).contiguous()
        win_Ts = torch.stack([v.T.detach() for v in active_vp_stack], dim=0).contiguous()
        win_ea = torch.stack([v.exposure_a.detach().view(()) for v in active_vp_stack], dim=0).contiguous()
        win_eb = torch.stack([v.exposure_b.detach().view(()) for v in active_vp_stack], dim=0).contiguous()
        win_m = torch.stack([v._kf_adam_m for v in active_vp_stack], dim=0).contiguous()
        win_v = torch.stack([v._kf_adam_v for v in active_vp_stack], dim=0).contiguous()
        win_st = torch.cat([v._kf_adam_step for v in active_vp_stack], dim=0).contiguous()
        win_opt_pose = [1 if (i < frames_to_optimize and active_vp_stack[i].uid != anchor_uid) else 0 for i in range(n_keep)]
        win_opt_exp = [1 if (active_vp_stack[i].uid != anchor_uid) else 0 for i in range(n_keep)]

        empty_nt = torch.empty((0, 0), dtype=torch.int32, device="cuda")

        with torch.no_grad():
            for it_idx in range(iters):
                self.iteration_count += 1
                self.last_sent += 1

                if prune:
                    rand_views = []
                else:
                    if n_rand_draw > 0:
                        r_idxs = torch.randperm(len(extra_rand_pool))[:n_rand_draw].tolist()
                        rand_views = [extra_rand_pool[i] for i in r_idxs]
                        for v in rand_views:
                            self._get_map_image(v, 1)
                            if map_div > 1:
                                self._get_map_image(v, map_div)
                            self._ensure_kf_adam_state(v)
                    else:
                        rand_views = []
                views = list(active_vp_stack) + rand_views
                B = len(views)
                n_rand = len(rand_views)

                # Use coarse 1/2-res for init phase, full-res for last `polish_4k` iters, optional div for steady prune
                if prune and self.initialized and prune_div > 0:
                    use_div = prune_div
                elif (
                    not prune
                    and not self.initialized
                    and coarse_ratio > 0.0
                    and iters > 1
                    and it_idx < int(iters * coarse_ratio)
                ):
                    use_div = 2
                elif not prune and polish_4k > 0 and iters > 1 and it_idx >= iters - polish_4k:
                    use_div = 1
                else:
                    use_div = map_div
                gt_imgs = [self._get_map_image(v, use_div) for v in views]
                lat_w = get_lat_weight(gt_imgs[0].shape[1], gt_imgs[0].device, torch.float32).view(-1).contiguous()

                if n_rand > 0:
                    Rs = torch.cat([win_Rs, torch.stack([v.R.detach() for v in rand_views], dim=0)], dim=0).contiguous()
                    Ts = torch.cat([win_Ts, torch.stack([v.T.detach() for v in rand_views], dim=0)], dim=0).contiguous()
                    exp_a = torch.cat([win_ea, torch.stack([v.exposure_a.detach().view(()) for v in rand_views], dim=0)], dim=0).contiguous()
                    exp_b = torch.cat([win_eb, torch.stack([v.exposure_b.detach().view(()) for v in rand_views], dim=0)], dim=0).contiguous()
                    kf_m = torch.cat([win_m, torch.zeros((n_rand, 8), dtype=torch.float32, device="cuda")], dim=0).contiguous()
                    kf_v = torch.cat([win_v, torch.zeros((n_rand, 8), dtype=torch.float32, device="cuda")], dim=0).contiguous()
                    kf_st = torch.cat([win_st, torch.zeros(n_rand, dtype=torch.int32, device="cuda")], dim=0).contiguous()
                else:
                    Rs, Ts, exp_a, exp_b, kf_m, kf_v, kf_st = win_Rs, win_Ts, win_ea, win_eb, win_m, win_v, win_st

                opt_pose_mask = torch.tensor(win_opt_pose + [0] * n_rand, dtype=torch.int32, device="cuda")
                opt_exp_mask = torch.tensor(win_opt_exp + [0] * n_rand, dtype=torch.int32, device="cuda")

                lrs, ms, vs, adam_step = self._get_gaussian_adam_buffers(advance_step=(not prune))
                tile_seed = (self.iteration_count * 2654435761) & 0xFFFFFFFF

                use_rand_bg = (not prune) and (os.environ.get("PANOGS_RANDOM_BG_MAP", "0") == "1")
                bg_iter = torch.rand(3, dtype=torch.float32, device="cuda") if use_rand_bg else self.background
                use_chunked = (not prune and self.initialized and view_chunk > 0 and view_chunk < B)
                do_prune_vis = (not prune) and prune_last and (it_idx == iters - 1) and (not use_chunked)
                if use_chunked:
                    _C.fast_mv_map_begin(
                        self.gaussians._xyz,
                        self.gaussians._features_dc,
                        self.gaussians._opacity,
                        self.gaussians._scaling,
                        self.gaussians._rotation,
                        Rs, Ts, B,
                    )
                    for vs_idx in range(0, B, view_chunk):
                        if yield_for_fe and yield_chunk_ms > 0.0 and busy_evt is not None and busy_evt.is_set():
                            deadline = time.perf_counter() + (yield_chunk_ms * 1e-3)
                            while busy_evt.is_set() and time.perf_counter() < deadline:
                                time.sleep(0.0005)
                        _C.fast_mv_map_accum_chunk(
                            self.gaussians._xyz,
                            vs_idx,
                            gt_imgs[vs_idx : vs_idx + view_chunk],
                            lat_w,
                            bg_iter,
                            exp_a, exp_b,
                            opt_pose_mask,
                            n_keep,
                            True,
                            True,
                            tile_prob,
                            tile_seed,
                            False,
                            empty_nt,
                        )
                    visible_any = _C.fast_mv_map_finish(
                        self.gaussians._xyz,
                        self.gaussians._features_dc,
                        self.gaussians._opacity,
                        self.gaussians._scaling,
                        self.gaussians._rotation,
                        ms["xyz"], vs["xyz"],
                        ms["f_dc"], vs["f_dc"],
                        ms["opacity"], vs["opacity"],
                        ms["scaling"], vs["scaling"],
                        ms["rotation"], vs["rotation"],
                        self.gaussians.max_radii2D,
                        self.gaussians.xyz_gradient_accum,
                        self.gaussians.denom,
                        adam_step,
                        lrs["xyz"], lrs["f_dc"], lrs["opacity"], lrs["scaling"], lrs["rotation"],
                        10.0,
                        Rs, Ts, exp_a, exp_b, kf_m, kf_v, kf_st,
                        opt_pose_mask, opt_exp_mask,
                        lr_trans, lr_rot, lr_exp,
                    )
                    n_touched_win = empty_nt
                else:
                    n_touched_win, visible_any = _C.fast_multiview_mapping_step(
                        self.gaussians._xyz,
                        self.gaussians._features_dc,
                        self.gaussians._opacity,
                        self.gaussians._scaling,
                        self.gaussians._rotation,
                        ms["xyz"], vs["xyz"],
                        ms["f_dc"], vs["f_dc"],
                        ms["opacity"], vs["opacity"],
                        ms["scaling"], vs["scaling"],
                        ms["rotation"], vs["rotation"],
                        self.gaussians.max_radii2D,
                        self.gaussians.xyz_gradient_accum,
                        self.gaussians.denom,
                        adam_step,
                        lrs["xyz"], lrs["f_dc"], lrs["opacity"], lrs["scaling"], lrs["rotation"],
                        10.0,
                        gt_imgs,
                        lat_w,
                        bg_iter,
                        Rs, Ts, exp_a, exp_b, kf_m, kf_v, kf_st,
                        opt_pose_mask, opt_exp_mask,
                        lr_trans, lr_rot, lr_exp,
                        n_keep,
                        not prune,
                        True,
                        1.0 if (prune or do_prune_vis) else tile_prob,
                        tile_seed,
                        prune or do_prune_vis,
                    )

                if prune:
                    self._update_vis_and_prune(current_window, n_touched_win)
                    return False

                # Keep updated window state in persistent GPU tensors
                if n_rand > 0:
                    win_Rs.copy_(Rs[:n_keep])
                    win_Ts.copy_(Ts[:n_keep])
                    win_ea.copy_(exp_a[:n_keep])
                    win_eb.copy_(exp_b[:n_keep])
                    win_m.copy_(kf_m[:n_keep])
                    win_v.copy_(kf_v[:n_keep])
                    win_st.copy_(kf_st[:n_keep])

                # Densify / prune
                update_gaussian = (
                    self.iteration_count % self.gaussian_update_every
                    == self.gaussian_update_offset
                )
                if update_gaussian:
                    custom_sz = os.environ.get("PANOGS_MAP_SIZE_TH")
                    eff_size_th = float(custom_sz) if custom_sz is not None else self.size_threshold
                    custom_op = os.environ.get("PANOGS_MIN_OPACITY")
                    eff_min_op = float(custom_op) if custom_op is not None else self.gaussian_th
                    eff_extent = max(2.0, float(self.gaussian_extent))
                    self.gaussians.densify_and_prune(
                        self.opt_params.densify_grad_threshold,
                        eff_min_op,
                        eff_extent,
                        eff_size_th,
                    )
                    gaussian_split = True

                if (self.iteration_count % self.gaussian_reset) == 0 and (
                    not update_gaussian
                ):
                    Log("Resetting the opacity of non-visible Gaussians")
                    self.gaussians.reset_opacity_nonvisible([visible_any])
                    gaussian_split = True

                self.gaussians.update_learning_rate(self.iteration_count)

                if (
                    do_prune_vis
                    and (not update_gaussian)
                    and n_touched_win.numel() > 0
                    and n_touched_win.shape[1] == self.gaussians._xyz.shape[0]
                ):
                    self._update_vis_and_prune(current_window, n_touched_win)
                    self._last_prune_done = True

            # Write final updated window poses, exposures, and Adam states back ONCE after all iters!
            for i in range(n_keep):
                if win_opt_pose[i]:
                    active_vp_stack[i].update_RT(win_Rs[i], win_Ts[i])
                if win_opt_exp[i]:
                    active_vp_stack[i].exposure_a.data.copy_(win_ea[i].view_as(active_vp_stack[i].exposure_a))
                    active_vp_stack[i].exposure_b.data.copy_(win_eb[i].view_as(active_vp_stack[i].exposure_b))
                if win_opt_pose[i] or win_opt_exp[i]:
                    active_vp_stack[i]._kf_adam_m.copy_(win_m[i])
                    active_vp_stack[i]._kf_adam_v.copy_(win_v[i])
                    active_vp_stack[i]._kf_adam_step.copy_(win_st[i : i + 1])

        return gaussian_split

    @staticmethod
    def _parent_alive():
        """Detect that the main thread is gone (safe inside containers where parent PID may be 1)."""
        import threading
        return threading.main_thread().is_alive()

    def _hole_seed_keyframes(self, max_new: int = 15000):
        kf_list = list(self.viewpoints.values())
        if not kf_list or self.gaussians._xyz.shape[0] == 0:
            return 0
        sample_kfs = kf_list[::2] if len(kf_list) > 20 else kf_list
        ref_img = sample_kfs[0].original_image
        H, W = int(ref_img.shape[1]), int(ref_img.shape[2])
        lon_1d = ((torch.arange(W, device="cuda", dtype=torch.float32) + 0.5) / W * 2.0 - 1.0) * math.pi
        lat_1d = (0.5 - (torch.arange(H, device="cuda", dtype=torch.float32) + 0.5) / H) * math.pi
        lat_g, lon_g = torch.meshgrid(lat_1d, lon_1d, indexing="ij")
        rays_hw3 = torch.stack(
            [torch.cos(lat_g) * torch.sin(lon_g), -torch.sin(lat_g), torch.cos(lat_g) * torch.cos(lon_g)],
            dim=-1,
        )
        new_xyz_l, new_rgb_l, new_sc_l = [], [], []
        with torch.no_grad():
            for cam in sample_kfs:
                pkg = render(cam, self.gaussians, self.pipeline_params, self.background)
                op_m = pkg["opacity"].squeeze(0)
                dep_m = pkg["depth"].squeeze(0)
                hole = op_m < 0.85
                if getattr(cam, "mask", None) is not None:
                    hole = hole & (cam.mask.to(op_m.device).squeeze(0) > 0.5)
                stride_mask = torch.zeros_like(hole)
                stride_mask[2::4, 2::4] = True
                ys, xs = torch.nonzero(hole & stride_mask, as_tuple=True)
                if ys.numel() == 0:
                    continue
                valid_d = dep_m[op_m > 0.7]
                med_d = float(valid_d.median().item()) if valid_d.numel() > 100 else 1.5
                d_clean = torch.where(op_m > 0.5, dep_m / op_m.clamp_min(0.5), torch.zeros_like(dep_m))
                d_pool = torch.nn.functional.avg_pool2d(d_clean[None, None], 17, stride=1, padding=8)[0, 0]
                w_pool = torch.nn.functional.avg_pool2d((op_m > 0.5).float()[None, None], 17, stride=1, padding=8)[0, 0]
                d_est = torch.where(w_pool > 0.05, d_pool / w_pool.clamp_min(0.05), torch.full_like(dep_m, med_d))
                d_sel = d_est[ys, xs].clamp(0.3, 8.0)
                p_cam = rays_hw3[ys, xs] * d_sel[:, None]
                p_w = (p_cam - cam.T[None, :]) @ cam.R
                gt_c = cam.original_image.cuda() if not cam.original_image.is_cuda else cam.original_image
                rgb_sel = gt_c[:, ys, xs].permute(1, 0)
                s0 = (d_sel * (2.0 * math.pi / W) * 4.0 * 0.7).clamp(0.008, 0.08)
                new_xyz_l.append(p_w)
                new_rgb_l.append(rgb_sel)
                new_sc_l.append(s0)
        if not new_xyz_l:
            return 0
        n_xyz = torch.cat(new_xyz_l, dim=0)
        n_rgb = torch.cat(new_rgb_l, dim=0)
        n_sc = torch.cat(new_sc_l, dim=0)
        if n_xyz.shape[0] > max_new:
            perm = torch.randperm(n_xyz.shape[0], device="cuda")[:max_new]
            n_xyz, n_rgb, n_sc = n_xyz[perm], n_rgb[perm], n_sc[perm]
        n_dc = ((n_rgb - 0.5) / 0.28209479177387814).unsqueeze(1)
        n_rest = torch.zeros((n_xyz.shape[0], self.gaussians._features_rest.shape[1], 3), device="cuda")
        n_op = torch.logit(torch.full((n_xyz.shape[0], 1), 0.7, device="cuda"))
        n_lsc = torch.log(n_sc)[:, None].repeat(1, 3)
        n_rot = torch.zeros((n_xyz.shape[0], 4), device="cuda")
        n_rot[:, 0] = 1.0
        n_kf = torch.zeros(n_xyz.shape[0], dtype=torch.int32, device="cuda")
        n_obs = torch.ones(n_xyz.shape[0], dtype=torch.int32, device="cuda")
        self.gaussians.densification_postfix(n_xyz, n_dc, n_rest, n_op, n_lsc, n_rot, n_kf, n_obs)
        return int(n_xyz.shape[0])

    def color_refinement(self):
        if os.environ.get("PANOGS_FAST_REFINE", "1") == "1" and len(self.viewpoints) > 0:
            t_ref0 = time.perf_counter()
            n_iters = int(os.environ.get("PANOGS_REFINE_ITERS", "1200"))
            Log(f"Starting fast hole-seeded surfel refinement ({n_iters} iters)")

            # Scene extent from optimized keyframe centers
            kf_cams = list(self.viewpoints.values())
            centers = torch.stack([-(v.R.detach().T @ v.T.detach()) for v in kf_cams], dim=0)
            span = (centers.max(dim=0).values - centers.min(dim=0).values).norm().item()
            extent = max(2.0, span * 1.5)
            W_img = int(kf_cams[0].original_image.shape[2])
            size_th = max(120, W_img // 8)

            # Configure refinement LRs with gentle exponential decay for xyz (never reset via update_learning_rate!)
            if not hasattr(self.gaussians, "spatial_lr_scale"):
                self.gaussians.spatial_lr_scale = 1.0
            xyz_lr_init, xyz_lr_final = 0.0003, 0.00003
            xyz_group = None
            for group in self.gaussians.optimizer.param_groups:
                if group["name"] == "xyz":
                    group["lr"] = xyz_lr_init
                    xyz_group = group
                elif group["name"] == "f_dc":
                    group["lr"] = 0.003
                elif group["name"] == "opacity":
                    group["lr"] = 0.04
                elif group["name"] == "scaling":
                    group["lr"] = 0.004
                elif group["name"] == "rotation":
                    group["lr"] = 0.002

            added = self._hole_seed_keyframes(max_new=int(os.environ.get("PANOGS_REFINE_MAX_SEED", "15000")))
            Log(f"Hole-seeded +{added} Gaussians (P={self.gaussians._xyz.shape[0]})")

            structural_similarity = ssim
            try:
                from fused_ssim import fused_ssim
                def structural_similarity(prediction, target):
                    return fused_ssim(prediction.unsqueeze(0), target.unsqueeze(0), padding="same")
            except Exception:
                pass

            max_log_elong = math.log(2.5)
            max_log_flat = math.log(8.0)
            op_weight = float(os.environ.get("PANOGS_REFINE_OP_WEIGHT", "0.02"))
            densify_steps = {int(n_iters * r) for r in (0.20, 0.42, 0.63)}
            log_ratio = math.log(xyz_lr_final / xyz_lr_init)
            for iteration in tqdm(range(1, n_iters + 1)):
                if xyz_group is not None:
                    t_lr = (iteration - 1) / max(1, n_iters - 1)
                    xyz_group["lr"] = xyz_lr_init * math.exp(t_lr * log_ratio)
                viewpoint_cam = kf_cams[random.randint(0, len(kf_cams) - 1)]
                rand_bg = torch.rand(3, dtype=torch.float32, device="cuda")
                render_pkg = render(
                    viewpoint_cam, self.gaussians, self.pipeline_params, rand_bg
                )
                image = render_pkg["render"]
                visibility_filter = render_pkg["visibility_filter"]
                radii = render_pkg["radii"]
                viewspace_pts = render_pkg["viewspace_points"]
                op_map = render_pkg["opacity"]

                gt_image = viewpoint_cam.original_image.cuda()
                if viewpoint_cam.mask is not None:
                    valid_mask = viewpoint_cam.mask.to(image.device) > 0.5
                    image_eval = torch.where(valid_mask.unsqueeze(0).expand_as(image), image, gt_image)
                    Ll1 = l1_loss(image_eval, gt_image)
                    loss_rgb = (1.0 - self.opt_params.lambda_dssim) * Ll1 + self.opt_params.lambda_dssim * (
                        1.0 - structural_similarity(image_eval, gt_image)
                    )
                    if op_weight > 0.0 and valid_mask.any():
                        loss_op = op_weight * (1.0 - op_map.squeeze(0)[valid_mask]).clamp_min(0.0).mean()
                    else:
                        loss_op = image.new_zeros(())
                else:
                    Ll1 = l1_loss(image, gt_image)
                    loss_rgb = (1.0 - self.opt_params.lambda_dssim) * Ll1 + self.opt_params.lambda_dssim * (
                        1.0 - structural_similarity(image, gt_image)
                    )
                    loss_op = op_weight * (1.0 - op_map).clamp_min(0.0).mean() if op_weight > 0.0 else image.new_zeros(())
                loss_geo = _surfel_scale_loss(
                    self.gaussians.get_scaling, max_elong_pen=2.5, min_flat_pen=0.35, extent=extent
                )
                loss = loss_rgb + loss_op + loss_geo
                loss.backward()
                with torch.no_grad():
                    self.gaussians.max_radii2D[visibility_filter] = torch.max(
                        self.gaussians.max_radii2D[visibility_filter],
                        radii[visibility_filter],
                    )
                    self.gaussians.add_densification_stats(viewspace_pts, visibility_filter)
                    if iteration in densify_steps:
                        self.gaussians.densify_and_prune(0.00018, 0.02, extent * 1.5, size_th)
                    self.gaussians.optimizer.step()
                    project_surfel_scale_inplace(self.gaussians._scaling.data, max_log_elong, max_log_flat)
                    self.gaussians.optimizer.zero_grad(set_to_none=True)
            torch.cuda.empty_cache()
            Log(f"Fast surfel refinement done in {time.perf_counter() - t_ref0:.2f}s (P={self.gaussians._xyz.shape[0]})")
            return

        Log("Starting color refinement")

        iteration_total = self.config["Training"].get("color_refinement_iterations", 26000)
        if not isinstance(iteration_total, int) or iteration_total < 1:
            raise ValueError("color_refinement_iterations must be a positive integer")
        structural_similarity = ssim
        if os.environ.get("PANOGS_FUSED_SSIM") == "1":
            from fused_ssim import fused_ssim

            def structural_similarity(prediction, target):
                return fused_ssim(prediction.unsqueeze(0), target.unsqueeze(0), padding="same")

        gate = RefinementGate() if os.environ.get("PANOGS_REFINE_SKIP") == "1" else None
        gate_start = iteration_total * 4 // 5
        for iteration in tqdm(range(1, iteration_total + 1)):
            viewpoint_idx_stack = list(self.viewpoints.keys())
            viewpoint_cam_idx = viewpoint_idx_stack.pop(
                random.randint(0, len(viewpoint_idx_stack) - 1)
            )
            viewpoint_cam = self.viewpoints[viewpoint_cam_idx]
            gt_image = viewpoint_cam.original_image.cuda()
            if (
                gate is not None
                and iteration > gate_start
                and os.environ.get("PANOGS_FAST_ENGINE") == "1"
            ):
                # Probe loss under no_grad so skipped draws never allocate fast-engine backward state.
                with torch.no_grad():
                    probe_img = render(
                        viewpoint_cam, self.gaussians, self.pipeline_params, self.background
                    )["render"]
                    probe_loss = (1.0 - self.opt_params.lambda_dssim) * l1_loss(
                        probe_img, gt_image
                    ) + self.opt_params.lambda_dssim * (
                        1.0 - structural_similarity(probe_img, gt_image)
                    )
                if not gate.use_backward(viewpoint_cam_idx, probe_loss.item()):
                    self.gaussians.update_learning_rate(iteration)
                    continue

            render_pkg = render(
                viewpoint_cam, self.gaussians, self.pipeline_params, self.background
            )
            image, visibility_filter, radii = (
                render_pkg["render"],
                render_pkg["visibility_filter"],
                render_pkg["radii"],
            )

            Ll1 = l1_loss(image, gt_image)
            loss = (1.0 - self.opt_params.lambda_dssim) * (
                Ll1
            ) + self.opt_params.lambda_dssim * (1.0 - structural_similarity(image, gt_image))
            if (
                gate is not None
                and iteration > gate_start
                and os.environ.get("PANOGS_FAST_ENGINE") != "1"
            ):
                if not gate.use_backward(viewpoint_cam_idx, loss.detach().item()):
                    self.gaussians.update_learning_rate(iteration)
                    continue
            loss.backward()
            with torch.no_grad():
                self.gaussians.max_radii2D[visibility_filter] = torch.max(
                    self.gaussians.max_radii2D[visibility_filter],
                    radii[visibility_filter],
                )
                self.gaussians.optimizer.step()
                surfel_on, log_el, log_fl = _get_surfel_env()
                if surfel_on:
                    project_surfel_scale_inplace(self.gaussians._scaling.data, log_el, log_fl)
                else:
                    project_max_log_aniso_inplace(self.gaussians._scaling.data, _get_max_log_aniso())
                self.gaussians.optimizer.zero_grad(set_to_none=True)
                self.gaussians.update_learning_rate(iteration)
        # Drop the transient render buffers of the last iteration before the
        # map is handed back to the frontend.
        torch.cuda.empty_cache()
        if gate is not None:
            Log(f"Color refinement skipped {gate.draws - gate.updates} of {gate.draws} late draws")
        Log("Map refinement done")

    def push_to_frontend(self, tag=None):
        self.last_sent = 0
        keyframes = []
        for kf_idx in self.current_window:
            kf = self.viewpoints[kf_idx]
            keyframes.append((kf_idx, kf.R.detach().clone(), kf.T.detach().clone()))

        if tag is None:
            tag = "sync_backend"

        snap = self.gaussians.snapshot_for_frontend()
        occ_copy = {k: v.detach().clone() for k, v in self.occ_aware_visibility.items()}
        evt = torch.cuda.Event(enable_timing=False)
        evt.record(torch.cuda.current_stream())
        msg = [tag, snap, occ_copy, keyframes, evt]
        self.frontend_queue.put(msg)

    def run(self):
        self.fatal_error = None
        try:
            self.backend_stream = torch.cuda.Stream(priority=0)
            with torch.cuda.stream(self.backend_stream):
                self._run_loop()
        except BaseException as e:
            self.fatal_error = e
            Log(f"Backend thread failed: {e}", tag="BackEnd")
            raise

    def _record_incoming_streams(self, viewpoint, depth_map=None, last_render_opacity=None):
        s = self.backend_stream
        for t in (viewpoint.R, viewpoint.T, viewpoint.original_image, depth_map, last_render_opacity):
            if torch.is_tensor(t) and t.is_cuda:
                t.record_stream(s)

    def _run_loop(self):
        self._idle_iters_since_kf = 0
        fast_eng = os.environ.get("PANOGS_FAST_ENGINE") == "1"
        default_steady_idle = "10" if fast_eng else "-1"
        default_init_idle = "0" if fast_eng else "-1"
        steady_idle_max = int(os.environ.get("PANOGS_BACKEND_IDLE_MAX", default_steady_idle))
        init_idle_max = int(os.environ.get("PANOGS_INIT_IDLE_MAX", default_init_idle))
        yield_for_fe = os.environ.get("PANOGS_BACKEND_YIELD_FE", "1" if fast_eng else "0") == "1"
        while True:
            if not self._parent_alive():
                Log("Parent process is gone, backend shutting down to free VRAM")
                break
            data = None
            if self.backend_queue.empty():
                if self.pause or len(self.current_window) == 0 or self.single_thread:
                    try:
                        data = self.backend_queue.get(timeout=0.005)
                    except Exception:
                        continue
                else:
                    # Frontend-priority idle scheduling (applies in BOTH init and steady state!)
                    if yield_for_fe:
                        busy_evt = getattr(self, "frontend_busy_event", None)
                        if busy_evt is not None and busy_evt.is_set():
                            try:
                                data = self.backend_queue.get(timeout=0.001)
                            except Exception:
                                continue
                    if data is None:
                        idle_limit = steady_idle_max if self.initialized else init_idle_max
                        if idle_limit >= 0 and self._idle_iters_since_kf >= idle_limit:
                            try:
                                data = self.backend_queue.get(timeout=0.005)
                            except Exception:
                                continue
                        else:
                            self.map(self.current_window)
                            self._idle_iters_since_kf += 1
                            push_every = min(10, idle_limit) if idle_limit > 0 else 10
                            if self.last_sent >= push_every:
                                self.map(self.current_window, prune=True, iters=1)
                                self.push_to_frontend()
                            continue
            if data is None:
                data = self.backend_queue.get()
            if data is not None:
                if data[0] == "stop":
                    break
                elif data[0] == "pause":
                    self.pause = True
                elif data[0] == "unpause":
                    self.pause = False
                elif data[0] == "color_refinement":
                    self.color_refinement()
                    self.push_to_frontend(tag="color_refinement_done")
                elif data[0] == "init":
                    cur_frame_idx = data[1]
                    viewpoint = data[2]
                    depth_map = data[3]
                    if len(data) >= 5 and data[4] is not None:
                        self.backend_stream.wait_event(data[4])
                    self._record_incoming_streams(viewpoint, depth_map)
                    Log("Resetting the system")
                    self.reset()

                    self.viewpoints[cur_frame_idx] = viewpoint
                    self.add_next_kf(
                        cur_frame_idx, viewpoint, depth_map=depth_map, init=True
                    )
                    print("start initialize map")
                    self.initialize_map(cur_frame_idx, viewpoint)
                    self.push_to_frontend("init")

                elif data[0] == "keyframe":
                    cur_frame_idx = data[1]
                    viewpoint = data[2]
                    current_window = data[3]
                    depth_map = data[4]
                    last_render_opacity = data[5]
                    if len(data) >= 7 and data[6] is not None:
                        self.backend_stream.wait_event(data[6])
                    self._record_incoming_streams(viewpoint, depth_map, last_render_opacity)

                    self.viewpoints[cur_frame_idx] = viewpoint
                    self.current_window = current_window
                    self.add_next_kf(cur_frame_idx, viewpoint, depth_map=depth_map, last_render_opacity=last_render_opacity)

                    opt_params = []
                    frames_to_optimize = self.config["Training"]["pose_window"]
                    steady_kf_iters = int(os.environ.get("PANOGS_STEADY_KF_ITERS", "10"))
                    iter_per_kf = self.mapping_itr_num if self.single_thread else steady_kf_iters
                    if not self.initialized:
                        if (
                            len(self.current_window)
                            == self.config["Training"]["window_size"]
                        ):
                            init_ba_pw = int(os.environ.get("PANOGS_INIT_BA_POSE_WINDOW", "0"))
                            frames_to_optimize = (
                                init_ba_pw
                                if init_ba_pw > 0
                                else (self.config["Training"]["window_size"] - 1)
                            )
                            iter_per_kf = int(os.environ.get("PANOGS_INIT_BA_ITERS", "100"))
                            Log("Performing initial BA for initialization")
                        else:
                            iter_per_kf = int(os.environ.get("PANOGS_INIT_KF_ITERS", str(self.mapping_itr_num)))
                    if self._can_use_fast_mv_mapping(self.current_window):
                        for kf_idx in self.current_window:
                            self._reset_kf_adam_state(self.viewpoints[kf_idx])
                    else:
                        opt_params = []
                        anchor_uid = self.config["Dataset"].get("start_frame", 0)
                        pose_lr_scale = float(os.environ.get("PANOGS_MAP_POSE_LR_SCALE", "0.5"))
                        for cam_idx in range(len(self.current_window)):
                            if self.current_window[cam_idx] == anchor_uid:
                                continue
                            viewpoint = self.viewpoints[current_window[cam_idx]]
                            if cam_idx < frames_to_optimize:
                                opt_params.append(
                                    {
                                        "params": [viewpoint.cam_rot_delta],
                                        "lr": self.config["Training"]["lr"]["cam_rot_delta"]
                                        * pose_lr_scale,
                                        "name": "rot_{}".format(viewpoint.uid),
                                    }
                                )
                                opt_params.append(
                                    {
                                        "params": [viewpoint.cam_trans_delta],
                                        "lr": self.config["Training"]["lr"][
                                            "cam_trans_delta"
                                        ]
                                        * pose_lr_scale,
                                        "name": "trans_{}".format(viewpoint.uid),
                                    }
                                )
                            opt_params.append(
                                {
                                    "params": [viewpoint.exposure_a],
                                    "lr": 0.01,
                                    "name": "exposure_a_{}".format(viewpoint.uid),
                                }
                            )
                            opt_params.append(
                                {
                                    "params": [viewpoint.exposure_b],
                                    "lr": 0.01,
                                    "name": "exposure_b_{}".format(viewpoint.uid),
                                }
                            )
                        self.keyframe_optimizers = torch.optim.Adam(opt_params)

                    fuse_prune = (
                        os.environ.get("PANOGS_FUSE_PRUNE_VIS", "0") == "1"
                        and self._can_use_fast_mv_mapping(self.current_window)
                        and int(os.environ.get("PANOGS_MAP_VIEW_CHUNK", "2" if self.initialized else "0")) == 0
                    )
                    coarse_ratio = (
                        float(os.environ.get("PANOGS_INIT_COARSE_RATIO", "0.0"))
                        if not self.initialized
                        else 0.0
                    )
                    self._last_prune_done = False
                    self.map(
                        self.current_window,
                        iters=iter_per_kf,
                        frames_to_optimize=frames_to_optimize,
                        prune_last=fuse_prune,
                        coarse_ratio=coarse_ratio,
                    )
                    if not self._last_prune_done:
                        self.map(self.current_window, prune=True, frames_to_optimize=frames_to_optimize)
                    self._idle_iters_since_kf = 0
                    self.push_to_frontend("keyframe")
                else:
                    raise Exception("Unprocessed data", data)
        if self.shutdown_ack is not None and self._parent_alive():
            self.frontend_queue.put(["stopped"])
            self.shutdown_ack.wait(timeout=15)
        elif hasattr(self.frontend_queue, "cancel_join_thread"):
            self.frontend_queue.cancel_join_thread()
        self.gaussians = None
        self.viewpoints = {}
        self.keyframe_optimizers = None
        return
