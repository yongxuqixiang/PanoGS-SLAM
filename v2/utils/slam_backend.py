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
        if scale_div <= 1 or (img.shape[2] // scale_div) < 512:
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

    def map(self, current_window, prune=False, iters=1, frames_to_optimize=None):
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
                            prune_coviz = 0
                        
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

    def _map_fast_multiview(
        self, current_window, viewpoint_stack, random_viewpoint_stack,
        frames_to_optimize, prune=False, iters=1,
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

                # Use full-res 4K for the last `polish_4k` iterations of multi-iter calls; optional fast div for steady prune visibility
                if prune and self.initialized and prune_div > 0:
                    use_div = prune_div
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

                use_chunked = (not prune and self.initialized and view_chunk > 0 and view_chunk < B)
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
                            self.background,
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
                        self.background,
                        Rs, Ts, exp_a, exp_b, kf_m, kf_v, kf_st,
                        opt_pose_mask, opt_exp_mask,
                        lr_trans, lr_rot, lr_exp,
                        n_keep,
                        not prune,
                        True,
                        1.0 if prune else tile_prob,
                        tile_seed,
                        prune,
                    )

                if prune:
                    self.occ_aware_visibility = {}
                    for idx in range(n_win):
                        kf_idx = current_window[idx]
                        self.occ_aware_visibility[kf_idx] = (n_touched_win[idx] > 0).long()
                    if len(current_window) == self.config["Training"]["window_size"]:
                        prune_mode = self.config["Training"]["prune_mode"]
                        prune_coviz = 2
                        if not self.initialized:
                            prune_coviz = 0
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
                    self.gaussians.densify_and_prune(
                        self.opt_params.densify_grad_threshold,
                        self.gaussian_th,
                        self.gaussian_extent,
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
        """Detect that the main process died (e.g. SIGKILL) and we are orphaned."""
        return os.getppid() != 1

    def color_refinement(self):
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
            render_pkg = render(
                viewpoint_cam, self.gaussians, self.pipeline_params, self.background
            )
            image, visibility_filter, radii = (
                render_pkg["render"],
                render_pkg["visibility_filter"],
                render_pkg["radii"],
            )

            gt_image = viewpoint_cam.original_image.cuda()
            Ll1 = l1_loss(image, gt_image)
            loss = (1.0 - self.opt_params.lambda_dssim) * (
                Ll1
            ) + self.opt_params.lambda_dssim * (1.0 - structural_similarity(image, gt_image))
            if gate is not None and iteration > gate_start:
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
        self.backend_stream = torch.cuda.Stream(priority=0)
        with torch.cuda.stream(self.backend_stream):
            self._run_loop()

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
            if self.backend_queue.empty():
                if self.pause:
                    time.sleep(0.005)
                    continue
                if len(self.current_window) == 0:
                    time.sleep(0.002)
                    continue

                if self.single_thread:
                    time.sleep(0.005)
                    continue
                # Frontend-priority idle scheduling (applies in BOTH init and steady state!)
                if yield_for_fe:
                    busy_evt = getattr(self, "frontend_busy_event", None)
                    if busy_evt is not None and busy_evt.is_set():
                        time.sleep(0.001)
                        continue
                idle_limit = steady_idle_max if self.initialized else init_idle_max
                if idle_limit >= 0 and self._idle_iters_since_kf >= idle_limit:
                    time.sleep(0.002)
                    continue
                self.map(self.current_window)
                self._idle_iters_since_kf += 1
                push_every = min(10, idle_limit) if idle_limit > 0 else 10
                if self.last_sent >= push_every:
                    self.map(self.current_window, prune=True, iters=1)
                    self.push_to_frontend()
            else:
                data = self.backend_queue.get()
                if data[0] == "stop":
                    break
                elif data[0] == "pause":
                    self.pause = True
                elif data[0] == "unpause":
                    self.pause = False
                elif data[0] == "color_refinement":
                    self.color_refinement()
                    self.push_to_frontend()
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

                    self.map(self.current_window, iters=iter_per_kf, frames_to_optimize=frames_to_optimize)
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
