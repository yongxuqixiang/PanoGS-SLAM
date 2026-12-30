import time
import json
import math
import os
from tracemalloc import start
from collections import defaultdict

import numpy as np  # pyright: ignore[reportMissingImports]
import torch  # pyright: ignore[reportMissingImports]
import torch.multiprocessing as mp  # pyright: ignore[reportMissingImports]
import torch.nn.functional as F  # pyright: ignore[reportMissingImports]

try:
    import cv2  # pyright: ignore[reportMissingImports]
    from PIL import Image
    HAS_VISUALIZATION_DEPS = True
except ImportError:
    HAS_VISUALIZATION_DEPS = False
    print("Warning: cv2 or PIL not available, depth visualization will be disabled")

from gaussian_splatting.gaussian_renderer import render
from gaussian_splatting.utils.graphics_utils import getProjectionMatrix2, getWorld2View2
from gui import gui_utils
from utils.camera_utils import Camera
from utils.eval_utils import eval_ate, save_gaussians
from utils.logging_utils import Log
from utils.nonkf_pose_prop import NonKFPosePropagator
from utils.multiprocessing_utils import clone_obj
from utils.pose_utils import update_pose
from utils.slam_utils import (
    get_loss_tracking,
    get_median_depth,
)

class Profiler:
    """Profiler recording per-operation timings."""
    def __init__(self):
        self.timings = defaultdict(list)
        self.current_section = None
        self.start_time = None
        
    def start(self, section_name):
        """Start timing an operation."""
        if self.start_time is not None:
            # Close any unfinished timing first
            self.end()
        self.current_section = section_name
        self.start_time = time.time()
        
    def end(self):
        """End the current timing."""
        if self.start_time is not None and self.current_section is not None:
            elapsed = time.time() - self.start_time
            self.timings[self.current_section].append(elapsed)
            self.current_section = None
            self.start_time = None
            
    def record(self, section_name, elapsed_time):
        """Record an operation duration directly."""
        self.timings[section_name].append(elapsed_time)
        
    def print_stats(self, frame_idx=None):
        """Print the statistics."""
        if frame_idx is not None:
            print(f"\n=== Frame {frame_idx} profiling ===")
        else:
            print(f"\n=== Profiling ===")
        
        total_time = 0
        for section, times in sorted(self.timings.items()):
            if times:
                avg_time = sum(times) / len(times)
                max_time = max(times)
                min_time = min(times)
                total = sum(times)
                total_time += total
                print(f"  {section:30s}: avg={avg_time*1000:6.2f}ms, "
                      f"max={max_time*1000:6.2f}ms, "
                      f"min={min_time*1000:6.2f}ms, total={total*1000:6.2f}ms, n={len(times)}")
        print(f"  total: {total_time*1000:.2f}ms")
        print("=" * 50)
        
    def clear(self):
        """Clear all records."""
        self.timings.clear()
        
    def get_total(self):
        """Return the total time."""
        return sum(sum(times) for times in self.timings.values())
try:
    from utils.depth_estimation import create_depth_estimator
except ImportError:
    create_depth_estimator = None


class FrontEnd(mp.Process):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.background = None
        self.pipeline_params = None
        self.frontend_queue = None
        self.backend_queue = None
        self.q_main2vis = None
        self.q_vis2main = None

        self.initialized = False
        self.kf_indices = []
        self.monocular = config["Training"]["monocular"]
        self.iteration_count = 0
        self.occ_aware_visibility = {}
        self.current_window = []

        self.reset = True
        self.requested_init = False
        self.requested_keyframe = 0
        self.use_every_n_frames = 1
        
        # Profiler
        self.profiler = Profiler()

        self.gaussians = None
        self._map_version = 0
        self.cameras = dict()
        self.use_gui = config["Results"]["use_gui"]
        self.device = "cuda:0"
        self.pause = False
        self.last_render_image = None  # kept for visualization
        self.last_render_opacity = None  # for opacity-guided sampling
        
        # Motion model: BA-safe tracking pose history for exact SE(3) constant-velocity prediction
        self.velocity_T = None  # translation velocity
        self.velocity_R = None  # rotation velocity (lie algebra)
        self._vel_hist = []     # [(frame_idx, R_track_clone, T_track_clone), ...]
        self.filter_alpha = config.get("Training", {}).get("velocity_filter_alpha", 0.2)  # filter coefficient
        self._nonkf_prop = NonKFPosePropagator(os.environ.get("PANOGS_NONKF_PROP", "none"))
        self._nonkf_online = os.environ.get("PANOGS_NONKF_ONLINE", "1") == "1"
        
        # Depth estimator
        self.depth_estimator = None
        self.use_depth_estimation = config.get("depth_estimation", {}).get("enabled", False)

        # Visualization config
        base_save_dir = config.get("Results", {}).get("save_dir") or "results"
        self.save_depth_visualization = config.get("depth_estimation", {}).get("save_visualization", True)
        self.visualization_dir = os.path.join(base_save_dir, "depth_visualization")

        # Rendered-image saving config
        self.save_render_images = config.get("Results", {}).get("save_render_images", True)
        self.render_images_dir = os.path.join(base_save_dir, "render_images")
        self.render_images_interval = config.get("Results", {}).get("render_images_interval", 100)  # save every 100 frames
        self.save_render_depth = config.get("Results", {}).get("save_render_depth", True)
        self.render_depth_dir = os.path.join(base_save_dir, "render_depth")
        
        
        # Edge-loss visualization config
        self.save_edge_loss_visualization = config.get("Training", {}).get("save_edge_loss_visualization", False)
        self.edge_loss_visualization_dir = os.path.join(base_save_dir, "edge_loss_visualization")
        self.edge_loss_visualization_interval = config.get("Training", {}).get("edge_loss_visualization_interval", 10)  # save every 10 frames
        
    def set_hyperparams(self):
        self.save_dir = self.config["Results"]["save_dir"]
        self.save_results = self.config["Results"]["save_results"]
        self.save_trj = self.config["Results"]["save_trj"]
        self.save_trj_kf_intv = self.config["Results"]["save_trj_kf_intv"]

        self.tracking_itr_num = self.config["Training"]["tracking_itr_num"]
        self.kf_interval = self.config["Training"]["kf_interval"]
        self.window_size = self.config["Training"]["window_size"]
        self.single_thread = self.config["Training"]["single_thread"]
        
        # First frame to process (default 0)
        self.start_frame = self.config["Dataset"].get("start_frame", 0)
        
        # Initialize the BiFuse depth estimator only when explicitly enabled
        depth_mode = os.environ.get("PANOGS_DEPTH_MODE", "geo_init").strip().lower()
        if depth_mode in ("geo_init", "none", "random", "random_compat"):
            self.use_depth_estimation = False
            self.depth_estimator = None
        elif depth_mode == "bifuse_fp32" and not self.use_depth_estimation:
            raise ValueError(
                "PANOGS_DEPTH_MODE=bifuse_fp32 conflicts with depth_estimation.enabled=false in config; "
                "enable depth_estimation in the config or unset PANOGS_DEPTH_MODE."
            )
        if self.use_depth_estimation:
            try:
                if create_depth_estimator is not None:
                    self.depth_estimator = create_depth_estimator(self.config)
                    model_type = self.config.get('depth_estimation', {}).get('model', 'bifuse')
                    pretrained_path = self.config.get('depth_estimation', {}).get('pretrained_path', 'default')
                    Log(f"Depth estimator enabled: weights={pretrained_path}")
                else:
                    if depth_mode == "bifuse_fp32":
                        raise RuntimeError("BiFuse depth estimation module is unavailable under PANOGS_DEPTH_MODE=bifuse_fp32")
                    Log("Depth estimation module unavailable, falling back to random depth")
                    self.use_depth_estimation = False
            except Exception as e:
                if depth_mode == "bifuse_fp32":
                    raise
                Log(f"Failed to initialize depth estimator: {e}, falling back to random depth")
                self.use_depth_estimation = False
        
        # Create the visualization directory
        if self.save_depth_visualization:
            os.makedirs(self.visualization_dir, exist_ok=True)
            Log(f"Depth visualization will be saved to: {self.visualization_dir}")
        
        # Create the rendered-image directory
        if self.save_render_images:
            os.makedirs(self.render_images_dir, exist_ok=True)
            Log(f"Render images will be saved to: {self.render_images_dir} (every {self.render_images_interval} frames)")
        
        # Create the rendered-depth directory
        if self.save_render_depth:
            os.makedirs(self.render_depth_dir, exist_ok=True)
            Log(f"Render depth will be saved to: {self.render_depth_dir} (every {self.render_images_interval} frames)")
        
        # Create the edge-loss visualization directory
        if self.save_edge_loss_visualization:
            os.makedirs(self.edge_loss_visualization_dir, exist_ok=True)
            Log(f"Edge loss visualization will be saved to: {self.edge_loss_visualization_dir} (every {self.edge_loss_visualization_interval} frames)")

    def save_depth_visualization_data(self, cur_frame_idx, gt_img, estimated_depth, initial_depth, valid_rgb):
        """Save depth-estimation visualization results."""
        if not self.save_depth_visualization or not HAS_VISUALIZATION_DEPS:
            return
        
        try:
            # Create the frame subdirectory
            frame_dir = os.path.join(self.visualization_dir, f"frame_{cur_frame_idx:06d}")
            os.makedirs(frame_dir, exist_ok=True)
            
            # Save the original image
            gt_img_np = gt_img.cpu().numpy().transpose(1, 2, 0)
            gt_img_uint8 = (np.clip(gt_img_np, 0, 1) * 255).astype(np.uint8)
            Image.fromarray(gt_img_uint8).save(os.path.join(frame_dir, "original_image.png"))
            
            # Save the valid-pixel mask
            valid_mask_np = valid_rgb.cpu().numpy().astype(np.uint8) * 255
            Image.fromarray(valid_mask_np, mode='L').save(os.path.join(frame_dir, "valid_mask.png"))
            
            # Save the estimated depth (normalized to 0-255)
            if estimated_depth is not None:
                depth_np = estimated_depth.cpu().numpy()
                depth_normalized = (depth_np - depth_np.min()) / (depth_np.max() - depth_np.min() + 1e-8)
                depth_colored = cv2.applyColorMap((depth_normalized * 255).astype(np.uint8), cv2.COLORMAP_JET)
                Image.fromarray(cv2.cvtColor(depth_colored, cv2.COLOR_BGR2RGB)).save(
                    os.path.join(frame_dir, "estimated_depth_colored.png")
                )
                
                # Save the raw depth values (for analysis)
                np.save(os.path.join(frame_dir, "estimated_depth.npy"), depth_np)
                
                # Save depth statistics
                depth_stats = {
                    "min": float(depth_np.min()),
                    "max": float(depth_np.max()),
                    "mean": float(depth_np.mean()),
                    "std": float(depth_np.std()),
                    "median": float(np.median(depth_np))
                }
                with open(os.path.join(frame_dir, "depth_stats.json"), 'w') as f:
                    json.dump(depth_stats, f, indent=2)
            
            # Save the final depth (scaled)
            if initial_depth is not None:
                final_depth_np = initial_depth.cpu().numpy()
                if final_depth_np.ndim == 3:
                    final_depth_np = final_depth_np[0]
                
                final_depth_normalized = (final_depth_np - final_depth_np.min()) / (final_depth_np.max() - final_depth_np.min() + 1e-8)
                final_depth_colored = cv2.applyColorMap((final_depth_normalized * 255).astype(np.uint8), cv2.COLORMAP_JET)
                Image.fromarray(cv2.cvtColor(final_depth_colored, cv2.COLOR_BGR2RGB)).save(
                    os.path.join(frame_dir, "final_depth_colored.png")
                )
                
                # Save the final depth values
                np.save(os.path.join(frame_dir, "final_depth.npy"), final_depth_np)
            
            # Save the comparison image (image + depth)
            if estimated_depth is not None and initial_depth is not None:
                self._save_comparison_image(frame_dir, gt_img_np, estimated_depth.cpu().numpy(), 
                                          initial_depth.cpu().numpy(), valid_rgb.cpu().numpy())
            
            Log(f"Depth visualization saved for frame {cur_frame_idx}")
            
        except Exception as e:
            Log(f"Failed to save depth visualization for frame {cur_frame_idx}: {e}")
    
    def _save_comparison_image(self, frame_dir, gt_img, estimated_depth, final_depth, valid_mask):
        """Save a comparison image."""
        try:
            # Build a 2x2 comparison
            fig_height, fig_width = gt_img.shape[:2]
            comparison = np.zeros((fig_height * 2, fig_width * 2, 3), dtype=np.uint8)
            
            # top-left: original
            comparison[:fig_height, :fig_width] = (gt_img * 255).astype(np.uint8)
            
            # top-right: estimated depth (colored)
            if estimated_depth.ndim == 3:
                estimated_depth = estimated_depth[0]
            depth_normalized = (estimated_depth - estimated_depth.min()) / (estimated_depth.max() - estimated_depth.min() + 1e-8)
            depth_colored = cv2.applyColorMap((depth_normalized * 255).astype(np.uint8), cv2.COLORMAP_JET)
            comparison[:fig_height, fig_width:] = cv2.cvtColor(depth_colored, cv2.COLOR_BGR2RGB)
            
            # bottom-left: final depth (colored)
            if final_depth.ndim == 3:
                final_depth = final_depth[0]
            final_depth_normalized = (final_depth - final_depth.min()) / (final_depth.max() - final_depth.min() + 1e-8)
            final_depth_colored = cv2.applyColorMap((final_depth_normalized * 255).astype(np.uint8), cv2.COLORMAP_JET)
            comparison[fig_height:, :fig_width] = cv2.cvtColor(final_depth_colored, cv2.COLOR_BGR2RGB)
            
            # bottom-right: valid mask
            valid_mask_3ch = np.stack([valid_mask * 255] * 3, axis=-1)
            comparison[fig_height:, fig_width:] = valid_mask_3ch.astype(np.uint8)
            
            # Add labels
            font = cv2.FONT_HERSHEY_SIMPLEX
            cv2.putText(comparison, "Original", (10, 30), font, 1, (255, 255, 255), 2)
            cv2.putText(comparison, "Estimated Depth", (fig_width + 10, 30), font, 1, (255, 255, 255), 2)
            cv2.putText(comparison, "Final Depth", (10, fig_height + 30), font, 1, (255, 255, 255), 2)
            cv2.putText(comparison, "Valid Mask", (fig_width + 10, fig_height + 30), font, 1, (255, 255, 255), 2)
            
            Image.fromarray(comparison).save(os.path.join(frame_dir, "comparison.png"))
            
        except Exception as e:
            Log(f"Failed to save comparison image: {e}")
    
    def save_edge_loss_visualization_data(self, cur_frame_idx, gt_image, render_image, 
                                          gt_edge_mask, render_edge_mask, distance_field=None):
        """Save edge-loss visualization results."""
        if not self.save_edge_loss_visualization or not HAS_VISUALIZATION_DEPS:
            return
        
        try:
            # Create the frame subdirectory
            frame_dir = os.path.join(self.edge_loss_visualization_dir, f"frame_{cur_frame_idx:06d}")
            os.makedirs(frame_dir, exist_ok=True)
            
            # Convert to numpy
            gt_img_np = gt_image.detach().cpu().numpy().transpose(1, 2, 0)
            gt_img_uint8 = (np.clip(gt_img_np, 0, 1) * 255).astype(np.uint8)
            
            render_img_np = render_image.detach().cpu().numpy().transpose(1, 2, 0)
            render_img_uint8 = (np.clip(render_img_np, 0, 1) * 255).astype(np.uint8)
            
            # Save the original image
            Image.fromarray(gt_img_uint8).save(os.path.join(frame_dir, "01_gt_image.png"))
            Image.fromarray(render_img_uint8).save(os.path.join(frame_dir, "02_render_image.png"))
            
            # Save the GT edge mask
            gt_edge_np = gt_edge_mask.detach().cpu().numpy()
            if gt_edge_np.ndim == 3:
                gt_edge_np = gt_edge_np[0]
            gt_edge_uint8 = (np.clip(gt_edge_np, 0, 1) * 255).astype(np.uint8)
            Image.fromarray(gt_edge_uint8, mode='L').save(os.path.join(frame_dir, "03_gt_edge_mask.png"))
            
            # Save the rendered edge mask
            render_edge_np = render_edge_mask.detach().cpu().numpy()
            if render_edge_np.ndim == 3:
                render_edge_np = render_edge_np[0]
            # Normalize to 0-255
            render_edge_normalized = (render_edge_np - render_edge_np.min()) / (render_edge_np.max() - render_edge_np.min() + 1e-8)
            render_edge_uint8 = (render_edge_normalized * 255).astype(np.uint8)
            Image.fromarray(render_edge_uint8, mode='L').save(os.path.join(frame_dir, "04_render_edge_mask.png"))
            
            # Save the distance field if present
            if distance_field is not None:
                dist_field_np = distance_field.detach().cpu().numpy()
                if dist_field_np.ndim == 3:
                    dist_field_np = dist_field_np[0]
                
                # Visualize the distance field with the jet colormap
                dist_field_colored = cv2.applyColorMap((dist_field_np / dist_field_np.max() * 255).astype(np.uint8), cv2.COLORMAP_JET)
                Image.fromarray(cv2.cvtColor(dist_field_colored, cv2.COLOR_BGR2RGB)).save(
                    os.path.join(frame_dir, "05_distance_field.png")
                )
                
                # Save the raw distance field
                np.save(os.path.join(frame_dir, "distance_field.npy"), dist_field_np)
            
            # Build the comparison (3x2 layout)
            self._save_edge_loss_comparison_image(
                frame_dir, gt_img_uint8, render_img_uint8, 
                gt_edge_np, render_edge_np, 
                distance_field.detach().cpu().numpy()[0] if distance_field is not None else None
            )
            
            Log(f"Edge loss visualization saved for frame {cur_frame_idx}")
            
        except Exception as e:
            Log(f"Failed to save edge loss visualization for frame {cur_frame_idx}: {e}")
    
    def _save_edge_loss_comparison_image(self, frame_dir, gt_img, render_img, 
                                         gt_edge, render_edge, distance_field=None):
        """Save an edge-loss comparison image."""
        try:
            h, w = gt_img.shape[:2]
            
            # Build the 3x2 layout
            if distance_field is not None:
                comparison = np.zeros((h * 2, w * 3, 3), dtype=np.uint8)
                n_cols = 3
            else:
                comparison = np.zeros((h * 2, w * 2, 3), dtype=np.uint8)
                n_cols = 2
            
            # Row 1: original and rendered
            comparison[:h, :w] = gt_img
            comparison[:h, w:2*w] = render_img
            
            # Row 2: GT edges and rendered edges
            gt_edge_3ch = np.stack([gt_edge * 255] * 3, axis=-1).astype(np.uint8)
            comparison[h:, :w] = gt_edge_3ch
            
            render_edge_normalized = (render_edge - render_edge.min()) / (render_edge.max() - render_edge.min() + 1e-8)
            render_edge_3ch = np.stack([render_edge_normalized * 255] * 3, axis=-1).astype(np.uint8)
            comparison[h:, w:2*w] = render_edge_3ch
            
            # Column 3: distance field if present
            if distance_field is not None and n_cols == 3:
                # Top: distance field
                dist_field_colored = cv2.applyColorMap(
                    (distance_field / distance_field.max() * 255).astype(np.uint8), 
                    cv2.COLORMAP_JET
                )
                comparison[:h, 2*w:] = cv2.cvtColor(dist_field_colored, cv2.COLOR_BGR2RGB)
                
                # Bottom: edge overlay comparison
                overlay = gt_img.copy()
                # GT edges: green
                overlay[gt_edge > 0.5] = [0, 255, 0]
                # Rendered edges: red
                render_edge_binary = render_edge_normalized > 0.5
                overlay[render_edge_binary] = [255, 0, 0]
                # Overlap: yellow
                overlap = (gt_edge > 0.5) & render_edge_binary
                overlay[overlap] = [255, 255, 0]
                comparison[h:, 2*w:] = overlay
            
            # Add labels
            font = cv2.FONT_HERSHEY_SIMPLEX
            font_scale = 0.8
            thickness = 2
            color = (255, 255, 255)
            
            cv2.putText(comparison, "GT Image", (10, 30), font, font_scale, color, thickness)
            cv2.putText(comparison, "Render Image", (w + 10, 30), font, font_scale, color, thickness)
            cv2.putText(comparison, "GT Edge", (10, h + 30), font, font_scale, color, thickness)
            cv2.putText(comparison, "Render Edge", (w + 10, h + 30), font, font_scale, color, thickness)
            
            if n_cols == 3:
                cv2.putText(comparison, "Distance Field", (2*w + 10, 30), font, font_scale, color, thickness)
                cv2.putText(comparison, "Edge Overlay", (2*w + 10, h + 30), font, font_scale, color, thickness)
                # Add the legend
                cv2.putText(comparison, "Green=GT", (2*w + 10, h + 60), font, 0.6, (0, 255, 0), 2)
                cv2.putText(comparison, "Red=Render", (2*w + 10, h + 85), font, 0.6, (255, 0, 0), 2)
                cv2.putText(comparison, "Yellow=Overlap", (2*w + 10, h + 110), font, 0.6, (255, 255, 0), 2)
            
            Image.fromarray(comparison).save(os.path.join(frame_dir, "00_comparison.png"))
            
        except Exception as e:
            Log(f"Failed to save edge loss comparison image: {e}")
    
    def _create_panoramic_depth_init(self, gt_img):
        """
        Create a smoother depth initialization for panoramic cameras,
        reducing numerical errors in spherical coordinate conversion.
        """
        height, width = gt_img.shape[1], gt_img.shape[2]
        
        # Build the spherical coordinate grid
        theta = torch.linspace(-torch.pi, torch.pi, width, device=gt_img.device)
        phi = torch.linspace(torch.pi/2, -torch.pi/2, height, device=gt_img.device)
        theta_grid, phi_grid = torch.meshgrid(theta, phi, indexing='xy')
        
        # Smooth depth distribution over the sphere
        # More conservative depths near the poles
        depth_base = 2.0 + 0.5 * torch.cos(phi_grid)  # smaller depth near the poles
        
        # Add image-content-based depth variation
        if gt_img.shape[0] == 3:  # RGB image
            gray = torch.mean(gt_img, dim=0)
            # Brightness as a depth prior (smoothed)
            depth_variation = 0.3 * (1.0 - gray)  # darker regions get larger depth
        else:
            depth_variation = torch.zeros_like(depth_base)
        
        # Smooth random noise to avoid sharp transitions in spherical coords
        noise = torch.randn_like(depth_base) * 0.1
        
        # Smaller noise near the ±pi seam
        boundary_mask = torch.abs(theta_grid) > 0.8 * torch.pi
        boundary_reduction = self.config["Training"].get("panoramic_boundary_noise_reduction", 0.3)
        noise[boundary_mask] *= boundary_reduction
        
        initial_depth = depth_base + depth_variation + noise
        
        # Keep depths within a reasonable range
        initial_depth = torch.clamp(initial_depth, 0.5, 5.0)
        
        return initial_depth.unsqueeze(0)
    
    def _fill_invalid_depth_with_nearest(self, depth_2d, valid_mask_2d, fallback_depth):
        """Pure-GPU fast invalid-depth filling via multi-step masked dilation (zero CPU/OpenCV roundtrip)."""
        with torch.no_grad():
            filled = torch.where(valid_mask_2d, depth_2d, torch.zeros_like(depth_2d))
            valid = valid_mask_2d.to(dtype=depth_2d.dtype)
            x = filled.unsqueeze(0).unsqueeze(0)
            m = valid.unsqueeze(0).unsqueeze(0)
            # 4 passes of 5x5 average dilation cover up to 8px radius in <0.3ms at 4K
            for _ in range(4):
                num = F.avg_pool2d(x, kernel_size=5, stride=1, padding=2)
                den = F.avg_pool2d(m, kernel_size=5, stride=1, padding=2)
                has_nb = (m < 0.5) & (den > 1e-6)
                x = torch.where(has_nb, num / den.clamp_min(1e-6), x)
                m = torch.where(has_nb, torch.ones_like(m), m)
            out = x.squeeze(0).squeeze(0)
            rem = m.squeeze(0).squeeze(0) < 0.5
            out = torch.where(rem, fallback_depth, out)
            return out

    def add_new_keyframe(self, cur_frame_idx, depth=None, opacity=None, init=False):
        rgb_boundary_threshold = self.config["Training"]["rgb_boundary_threshold"]
        self.kf_indices.append(cur_frame_idx)
        viewpoint = self.cameras[cur_frame_idx]
        gt_img = viewpoint.original_image.cuda()
        if rgb_boundary_threshold < 0.0:
            valid_rgb = torch.ones((gt_img.shape[1], gt_img.shape[2]), dtype=torch.bool, device=gt_img.device)
        else:
            valid_rgb = (gt_img.sum(dim=0) > rgb_boundary_threshold)
        median_depth = 0.0
        # print("valid_rgb", valid_rgb.shape)
        if self.monocular:
            if depth is None:
                # Depth network or random initialization
                estimated_depth = None
                if self.use_depth_estimation and self.depth_estimator is not None:
                    try:
                        # Use the BiFuse depth estimator
                        estimated_depth = self.depth_estimator.estimate_depth(
                            gt_img, 
                            target_size=(gt_img.shape[1], gt_img.shape[2])
                        )
                        
                        # Depth scaling (scene dependent)
                        depth_scale = self.config.get("depth_estimation", {}).get("depth_scale", 1.0)
                        initial_depth = estimated_depth.unsqueeze(0) * depth_scale
                        initial_depth += torch.randn_like(initial_depth) * 0.2
                        model_type = self.config.get('depth_estimation', {}).get('model', 'bifuse')
                        Log(f"BiFuse depth estimation, frame {cur_frame_idx}")
                    except Exception as e:
                        if os.environ.get("PANOGS_DEPTH_MODE", "geo_init").strip().lower() == "bifuse_fp32":
                            raise
                        Log(f"Depth estimation failed: {e}, using random depth")
                        estimated_depth = None
                        initial_depth = 2 * torch.ones(1, gt_img.shape[1], gt_img.shape[2])
                        initial_depth += torch.randn_like(initial_depth) * 0.3
                else:
                    geo_depth = None
                    depth_mode = os.environ.get("PANOGS_DEPTH_MODE", "geo_init").strip().lower()
                    if depth_mode == "geo_init" and init:
                        try:
                            from utils.pano_geo_init import try_geometric_depth_init
                            geo_depth, geo_info = try_geometric_depth_init(
                                self.dataset, cur_frame_idx, gt_img
                            )
                            if geo_depth is not None:
                                initial_depth = geo_depth.unsqueeze(0)
                                initial_depth = initial_depth * (
                                    1.0 + torch.randn_like(initial_depth) * 0.03
                                )
                                Log(
                                    f"GeoInit k+{geo_info['offset']}: m={geo_info['n_matches']} "
                                    f"inl={geo_info['n_inliers']} tri={geo_info['n_tri']} "
                                    f"rot={geo_info['rot_deg']:.1f}deg par={geo_info['med_parallax_deg']:.2f}deg "
                                    f"({geo_info['total_ms']:.1f} ms: E={geo_info['e_ms']:.1f}, pp={geo_info['pp_ms']:.1f})"
                                )
                            else:
                                Log(f"GeoInit fallback to sphere: {geo_info}")
                        except Exception as e:
                            Log(f"GeoInit failed ({e}), falling back to sphere")
                    if geo_depth is None:
                        initial_depth = 2.0 * torch.ones(
                            1, gt_img.shape[1], gt_img.shape[2], device=gt_img.device, dtype=gt_img.dtype
                        )
                        initial_depth += torch.randn_like(initial_depth) * 0.3
                
                # Save depth-estimation visualization
                if self.save_depth_visualization and (init or cur_frame_idx % 10 == 0):  # at init and every 10 frames
                    self.save_depth_visualization_data(cur_frame_idx, gt_img, estimated_depth, initial_depth, valid_rgb)
            else:
                depth = depth.detach().clone()
                opacity = opacity.detach()
                use_inv_depth = False
               
                if use_inv_depth:
                    inv_depth = 1.0 / depth
                    inv_median_depth, inv_std, valid_mask = get_median_depth(
                        inv_depth, opacity, mask=valid_rgb, return_std=True
                    )
                    invalid_depth_mask = torch.logical_or(
                        inv_depth > inv_median_depth + inv_std,
                        inv_depth < inv_median_depth - inv_std,
                    )
                    invalid_depth_mask = torch.logical_or(
                        invalid_depth_mask, ~valid_mask
                    )
                    inv_depth[invalid_depth_mask] = inv_median_depth
                    inv_initial_depth = inv_depth + torch.randn_like(
                        inv_depth
                    ) * torch.where(invalid_depth_mask, inv_std * 0.5, inv_std * 0.2)
                    initial_depth = 1.0 / inv_initial_depth
                else:

                    # depth_filled, local_std, valid_mask = get_median_depth(
                    #     depth, opacity, mask=valid_rgb, return_std=True
                    # )
                    # invalid_depth_mask = ~valid_mask
                    # initial_depth = depth_filled + torch.randn_like(depth_filled) * torch.where(
                    #     invalid_depth_mask, local_std * 0.5, local_std * 0.2
                    # )
                    
                    depth_median, local_std, valid_mask = get_median_depth(
                        depth, opacity, mask=valid_rgb, return_std=True
                    )
                    depth_2d = depth.squeeze(0)
                    valid_mask_2d = valid_mask.squeeze(0) if valid_mask.ndim == 3 else valid_mask
                    depth_filled = self._fill_invalid_depth_with_nearest(
                        depth_2d, valid_mask_2d, depth_median
                    ).unsqueeze(0)
                    
                    invalid_depth_mask = ~valid_mask
                    initial_depth = depth_filled + torch.randn_like(depth_filled) * torch.where(
                        invalid_depth_mask, local_std * 0.5, local_std * 0.2
                    )
            if initial_depth.ndimension() == 3:
                return initial_depth[0].detach()
            else:
                return initial_depth.detach()
        # use the observed depth
        initial_depth = torch.from_numpy(viewpoint.depth).unsqueeze(0)
        initial_depth[~valid_rgb.cpu()] = 0  # Ignore the invalid rgb pixels
        return initial_depth[0].numpy()

    def rotation_matrix_to_axis_angle(self, R):
        """
        Convert a rotation matrix to axis-angle (lie algebra).
        R: 3x3 rotation matrix
        Returns: 3-vector (axis-angle)
        """
        # Inverse Rodrigues formula
        theta = torch.acos(torch.clamp((torch.trace(R) - 1) / 2, -1.0, 1.0))
        
        if theta.abs() < 1e-6:
            # Tiny rotation; return zero
            return torch.zeros(3, device=R.device)
        
        # Extract the rotation axis
        w = torch.stack([
            R[2, 1] - R[1, 2],
            R[0, 2] - R[2, 0],
            R[1, 0] - R[0, 1]
        ]) / (2 * torch.sin(theta))
        
        return w * theta
    
    def axis_angle_to_rotation_matrix(self, w):
        """
        Convert axis-angle (lie algebra) to a rotation matrix.
        w: 3-vector (axis-angle)
        Returns: 3x3 rotation matrix
        """
        theta = torch.norm(w)
        
        if theta < 1e-6:
            # Tiny rotation; return identity
            return torch.eye(3, device=w.device)
        
        # Normalize the rotation axis
        k = w / theta
        
        # Build the skew-symmetric matrix
        K = torch.tensor([
            [0, -k[2], k[1]],
            [k[2], 0, -k[0]],
            [-k[1], k[0], 0]
        ], device=w.device)
        
        # Rodrigues formula
        R = torch.eye(3, device=w.device) + torch.sin(theta) * K + (1 - torch.cos(theta)) * (K @ K)
        return R

    def initialize(self, cur_frame_idx, viewpoint):
        self.initialized = not self.monocular
        self.kf_indices = []
        self.iteration_count = 0
        self.occ_aware_visibility = {}
        self.current_window = []
        
        # Reset the velocity estimate
        self.velocity_T = None
        self.velocity_R = None
        self._vel_hist = []
        self._nonkf_prop.reset()
        
        # remove everything from the queues
        while not self.backend_queue.empty():
            self.backend_queue.get()

        # Initialise the frame at the ground truth pose
        viewpoint.update_RT(viewpoint.R_gt, viewpoint.T_gt)
        self._vel_hist = [(cur_frame_idx, viewpoint.R.detach().clone(), viewpoint.T.detach().clone())]

        self.kf_indices = []
        depth_map = self.add_new_keyframe(cur_frame_idx, init=True)
        self.request_init(cur_frame_idx, viewpoint, depth_map)
        self.reset = False

    @staticmethod
    def _predict_pose_se3(R_base, T_base, R_p1, T_p1, R_p2, T_p2, gamma, median_depth_t=None, max_rot_rad=0.14):
        """Exact damped SE(3) constant-velocity prediction on GPU with outlier guard (1 tiny bool check).
        Computes delta = G_p1 @ G_p2^{-1} from pure tracking history (immune to single-KF BA jumps),
        and applies exp(gamma * log(delta)) on top of BA-refined base pose (R_base, T_base).
        """
        with torch.no_grad():
            R_d = R_p1 @ R_p2.T
            t_d = T_p1 - (R_d @ T_p2)

            tr = R_d[0, 0] + R_d[1, 1] + R_d[2, 2]
            cos_th = torch.clamp((tr - 1.0) * 0.5, -1.0, 1.0)
            th = torch.acos(cos_th)
            t_norm = torch.linalg.vector_norm(t_d)
            if torch.is_tensor(median_depth_t):
                max_trans = torch.clamp(median_depth_t.to(device=R_base.device, dtype=R_base.dtype) * 0.12, min=0.35)
            else:
                max_trans = torch.tensor(0.35, device=R_base.device, dtype=R_base.dtype)

            bad = (th > max_rot_rad) | (t_norm > max_trans) | (~torch.isfinite(th)) | (~torch.isfinite(t_norm))
            if bool(bad.item()):
                return R_base, T_base, False

            skew_v = 0.5 * torch.stack([
                R_d[2, 1] - R_d[1, 2],
                R_d[0, 2] - R_d[2, 0],
                R_d[1, 0] - R_d[0, 1],
            ])
            small = th < 1e-4
            th_safe = torch.where(small, torch.ones_like(th), th)
            sin_th = torch.sin(th_safe)
            cos_t = torch.cos(th_safe)
            th2 = th * th
            w_scale = torch.where(small, 1.0 + th2 / 6.0, th_safe / sin_th.clamp_min(1e-8))
            w = skew_v * w_scale
            c_inv = torch.where(
                small,
                (1.0 / 12.0) + th2 / 720.0,
                (1.0 / (th_safe * th_safe)) - (1.0 + cos_t) / (2.0 * th_safe * sin_th.clamp_min(1e-8)),
            )

            I3 = torch.eye(3, device=R_base.device, dtype=R_base.dtype)
            zero = torch.zeros((), device=R_base.device, dtype=R_base.dtype)
            Omega = torch.stack([
                torch.stack([zero, -w[2], w[1]]),
                torch.stack([w[2], zero, -w[0]]),
                torch.stack([-w[1], w[0], zero]),
            ])
            Omega2 = Omega @ Omega
            V_inv = I3 - 0.5 * Omega + c_inv * Omega2
            rho = V_inv @ t_d

            th_k = th * gamma
            small_k = th_k < 1e-4
            th_k_safe = torch.where(small_k, torch.ones_like(th_k), th_k)
            sk = torch.sin(th_k_safe)
            ck = torch.cos(th_k_safe)
            tk2 = th_k * th_k
            tk2_safe = th_k_safe * th_k_safe
            A = torch.where(small_k, 1.0 - tk2 / 6.0, sk / th_k_safe)
            B = torch.where(small_k, 0.5 - tk2 / 24.0, (1.0 - ck) / tk2_safe)
            C = torch.where(small_k, (1.0 / 6.0) - tk2 / 120.0, (th_k_safe - sk) / (tk2_safe * th_k_safe))

            Om_k = Omega * gamma
            Om_k2 = Omega2 * (gamma * gamma)
            R_step = I3 + A * Om_k + B * Om_k2
            V_k = I3 + B * Om_k + C * Om_k2
            t_step = V_k @ (rho * gamma)

            R_pred = R_step @ R_base
            T_pred = (R_step @ T_base) + t_step
            return R_pred, T_pred, True

    def tracking(self, cur_frame_idx, viewpoint, need_final_render=True):
        start_time = time.time()
        
        # Profiling: pose initialization
        self.profiler.start("tracking_pose_init")
        prev_idx = cur_frame_idx - self.use_every_n_frames
        prev = self.cameras[prev_idx]
        prev_R_snap = prev.R.detach().clone()
        prev_T_snap = prev.T.detach().clone()
        cv_used = False
        use_cv = os.environ.get("PANOGS_CV_PREDICT", "0") == "1"
        cv_in_init = os.environ.get("PANOGS_CV_IN_INIT", "0") == "1"
        if use_cv and (self.initialized or cv_in_init) and len(self._vel_hist) >= 2:
            f1, R1, T1 = self._vel_hist[-1]
            f2, R2, T2 = self._vel_hist[-2]
            if f1 == prev_idx and (f1 - f2) == self.use_every_n_frames:
                gamma = float(os.environ.get("PANOGS_CV_DAMPING", "0.95"))
                R_pred, T_pred, cv_used = self._predict_pose_se3(
                    prev.R, prev.T, R1, T1, R2, T2, gamma,
                    median_depth_t=getattr(self, "median_depth", None),
                    max_rot_rad=0.14,
                )
                viewpoint.update_RT(R_pred, T_pred)
            else:
                viewpoint.update_RT(prev.R, prev.T)
        else:
            viewpoint.update_RT(prev.R, prev.T)

        self.profiler.end()

        # Fast CUDA-Graph fused tracking loop (InstantGS zero-sync + fused L_pano + direct dL_dtau + fused Adam/SE3)
        if (
            os.environ.get("PANOGS_FAST_ENGINE") == "1"
            and self.monocular
            and self.gaussians.active_sh_degree == 0
            and not self.use_gui
            and not self.save_render_images
            and not self.save_render_depth
            and getattr(self.gaussians, "_cached_cov3D", None) is not None
            and getattr(self.gaussians, "_cached_rgb", None) is not None
            and getattr(self.gaussians, "_cached_opacity", None) is not None
            and self.gaussians._xyz.shape[0] > 0
        ):
            from odgs_gaussian_rasterization import _C
            from utils.slam_utils import get_lat_weight

            busy_evt = getattr(self, "frontend_busy_event", None)
            was_busy = busy_evt.is_set() if busy_evt is not None else False
            if busy_evt is not None and not was_busy:
                busy_evt.set()
            try:
                gt_img = viewpoint.original_image
                if gt_img.device.type != "cuda":
                    gt_img = gt_img.cuda()
                    viewpoint.original_image = gt_img
                _, H, W = gt_img.shape
                lr_t = float(self.config["Training"]["lr"]["cam_trans_delta"])
                lr_r = float(self.config["Training"]["lr"]["cam_rot_delta"])
                pmask_full = (
                    viewpoint.mask.to(device=gt_img.device, dtype=torch.float32).view(H, W).contiguous()
                    if viewpoint.mask is not None
                    else torch.empty(0, device=gt_img.device, dtype=torch.float32)
                )

                # Coarse-to-Fine Panoramic Pyramid Tracking (bucketed Pcap CUDA Graphs!)
                use_pyramid = (
                    os.environ.get("PANOGS_PYRAMID_TRACK", "0") == "1"
                    and W >= 640
                    and H >= 320
                )
                with torch.no_grad():
                    if use_pyramid:
                        if not self.initialized and os.environ.get("PANOGS_PYRAMID_INIT_SCHEDULE"):
                            if cv_used and os.environ.get("PANOGS_PYRAMID_INIT_CV_SCHEDULE"):
                                sched_str = os.environ.get("PANOGS_PYRAMID_INIT_CV_SCHEDULE")
                            else:
                                sched_str = os.environ.get("PANOGS_PYRAMID_INIT_SCHEDULE")
                        else:
                            sched_str = os.environ.get("PANOGS_PYRAMID_SCHEDULE", "24,8,4")
                        n0, n1, n2 = [int(x.strip()) for x in sched_str.split(",")]
                        # Pose-safety guard: whenever CV is enabled in steady state but unavailable
                        # (e.g., first 2 frames or outlier rejection), upgrade to full wide-basin
                        # fallback schedule so a tight CV schedule never under-converges!
                        if self.initialized and (n0 == 0 or use_cv) and not cv_used:
                            fb_str = os.environ.get("PANOGS_PYRAMID_FALLBACK_SCHEDULE", "20,6,3")
                            n0, n1, n2 = [int(x.strip()) for x in fb_str.split(",")]
                        lr_str = os.environ.get("PANOGS_PYRAMID_LRS", "1.0,0.35,0.12")
                        m0, m1, m2 = [float(x.strip()) for x in lr_str.split(",")]
                        es_pyr = float(os.environ.get("PANOGS_TRACK_EARLY_STOP", "0.0"))
                        levels = []
                        if n0 > 0:
                            gt_q4 = F.interpolate(gt_img.unsqueeze(0), size=(H // 4, W // 4), mode="area").squeeze(0).contiguous()
                            pm_q4 = (
                                F.interpolate(pmask_full.unsqueeze(0).unsqueeze(0), size=(H // 4, W // 4), mode="nearest").squeeze(0).squeeze(0).contiguous()
                                if pmask_full.numel() > 0 else pmask_full
                            )
                            levels.append((gt_q4, pm_q4, n0, m0, es_pyr, max(4, min(8, n0)), False))
                        if n1 > 0:
                            gt_h2 = gt_img[:, ::2, ::2].contiguous()
                            pm_h2 = (
                                pmask_full[::2, ::2].contiguous()
                                if pmask_full.numel() > 0 else pmask_full
                            )
                            levels.append((gt_h2, pm_h2, n1, m1, es_pyr, max(3, min(5, n1)), False))
                        levels.append((gt_img, pmask_full, max(1, n2), m2, es_pyr, max(2, min(4, max(1, n2))), bool(need_final_render)))

                        for lvl_img, lvl_pm, lvl_iters, lvl_lrm, lvl_es, lvl_chk, lvl_ret in levels:
                            lvl_h = lvl_img.shape[1]
                            lvl_lat = get_lat_weight(lvl_h, lvl_img.device, lvl_img.dtype).view(-1).contiguous()
                            image, depth, opacity, n_touched, _iters = _C.fast_tracking_loop(
                                self.gaussians._xyz,
                                self.gaussians._cached_cov3D,
                                self.gaussians._cached_rgb,
                                self.gaussians._cached_opacity,
                                viewpoint.R,
                                viewpoint.T,
                                viewpoint.exposure_a.data,
                                viewpoint.exposure_b.data,
                                lvl_img,
                                lvl_lat,
                                self.background,
                                lvl_pm,
                                int(self._map_version),
                                lr_t * lvl_lrm,
                                lr_r * lvl_lrm,
                                0.01 * lvl_lrm,
                                int(lvl_iters),
                                lvl_es,
                                int(lvl_chk),
                                lvl_ret,
                            )
                    else:
                        lat_w = get_lat_weight(H, gt_img.device, gt_img.dtype).view(-1).contiguous()
                        early_stop = float(os.environ.get("PANOGS_TRACK_EARLY_STOP", "0.0"))
                        check_every = int(os.environ.get("PANOGS_TRACK_CHECK_EVERY", "10"))
                        image, depth, opacity, n_touched, _iters = _C.fast_tracking_loop(
                            self.gaussians._xyz,
                            self.gaussians._cached_cov3D,
                            self.gaussians._cached_rgb,
                            self.gaussians._cached_opacity,
                            viewpoint.R,
                            viewpoint.T,
                            viewpoint.exposure_a.data,
                            viewpoint.exposure_b.data,
                            gt_img,
                            lat_w,
                            self.background,
                            pmask_full,
                            int(self._map_version),
                            lr_t,
                            lr_r,
                            0.01,
                            int(self.tracking_itr_num),
                            early_stop,
                            check_every,
                            bool(need_final_render),
                        )
                    if need_final_render:
                        self.last_render_image = image
                        self.last_render_opacity = opacity
                        self.median_depth = get_median_depth(depth, opacity)
                    # Record immutable tracking pose for BA-safe constant-velocity prediction
                    self._vel_hist.append((cur_frame_idx, viewpoint.R.detach().clone(), viewpoint.T.detach().clone()))
                    if len(self._vel_hist) > 4:
                        self._vel_hist.pop(0)
                    self._nonkf_prop.record_step(prev_idx, prev_R_snap, prev_T_snap, cur_frame_idx, viewpoint.R, viewpoint.T)
            finally:
                if busy_evt is not None and not was_busy:
                    busy_evt.clear()
            return {
                "render": image,
                "depth": depth,
                "opacity": opacity,
                "n_touched": n_touched,
            }
        
        # Profiling: optimizer setup
        self.profiler.start("tracking_optimizer_setup")
        opt_params = []
        opt_params.append(
            {
                "params": [viewpoint.cam_rot_delta],
                "lr": self.config["Training"]["lr"]["cam_rot_delta"],
                "name": "rot_{}".format(viewpoint.uid),
            }
        )
        opt_params.append(
            {
                "params": [viewpoint.cam_trans_delta],
                "lr": self.config["Training"]["lr"]["cam_trans_delta"],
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

        
        pose_optimizer = torch.optim.Adam(opt_params)
        self.profiler.end()

        
        pose_only = os.environ.get("PANOGS_POSE_ONLY") == "1"
        for tracking_itr in range(self.tracking_itr_num):
            
            # Profiling: rendering
            self.profiler.start("tracking_render")
            render_pkg = render(
                viewpoint, self.gaussians, self.pipeline_params, self.background,
                pose_only=pose_only,
            )
            
            self.profiler.end()
            
            image, depth, opacity = (
                render_pkg["render"],
                render_pkg["depth"],
                render_pkg["opacity"],
            )
            # Clear the previous iteration gradients
            pose_optimizer.zero_grad()
            # Profiling: loss computation
            self.profiler.start("tracking_loss")
            loss_tracking = get_loss_tracking(
                self.config, image, depth, opacity, viewpoint
            )
            self.profiler.end()
            
            # Profiling: backward
            self.profiler.start("tracking_backward")
            loss_tracking.backward()
            self.profiler.end()
            
            with torch.no_grad():
                self.last_render_image = render_pkg["render"]
                self.last_render_opacity = render_pkg["opacity"]  # save opacity for next-frame sampling
        
                 # Save rendered images
                if self.save_render_images and cur_frame_idx % self.render_images_interval == 0 and tracking_itr == 0:
                    # Save the rendered image
                    image_np = image.detach().cpu().numpy()
                    image_np = np.transpose(image_np, (1, 2, 0))
                    image_uint8 = (np.clip(image_np, 0, 1) * 255).astype(np.uint8)
                    render_image_path = os.path.join(self.render_images_dir, f"render_frame_{cur_frame_idx:06d}.png")
                    Image.fromarray(image_uint8).save(render_image_path)
                
                # Save rendered depth at the same interval (raw + colormap)
                if self.save_render_depth and cur_frame_idx % self.render_images_interval == 0 and tracking_itr == 0:
                    depth_np = depth.detach().cpu().numpy()
                    if depth_np.ndim == 3:
                        depth_np = depth_np[0] if depth_np.shape[0] == 1 else np.squeeze(depth_np)
                    depth_np = depth_np.astype(np.float32)
                    
                    depth_npy_path = os.path.join(self.render_depth_dir, f"render_depth_{cur_frame_idx:06d}.npy")
                    np.save(depth_npy_path, depth_np)
                    
                    valid_mask = np.isfinite(depth_np) & (depth_np > 0)
                    if np.any(valid_mask):
                        depth_min = float(depth_np[valid_mask].min())
                        depth_max = float(depth_np[valid_mask].max())
                        depth_vis = np.zeros_like(depth_np, dtype=np.uint8)
                        if depth_max > depth_min:
                            depth_norm = (depth_np[valid_mask] - depth_min) / (depth_max - depth_min + 1e-8)
                            depth_vis[valid_mask] = (depth_norm * 255).astype(np.uint8)
                        depth_colored = cv2.applyColorMap(depth_vis, cv2.COLORMAP_JET)
                        depth_png_path = os.path.join(self.render_depth_dir, f"render_depth_{cur_frame_idx:06d}.png")
                        Image.fromarray(cv2.cvtColor(depth_colored, cv2.COLOR_BGR2RGB)).save(depth_png_path)
                
                # Profiling: optimizer and pose update
                # Note: torch.cuda.Event would time more precisely than time.time()
                self.profiler.start("tracking_optimizer_step")
                pose_optimizer.step()
                self.profiler.end()
                
                self.profiler.start("tracking_update_pose")
                converged = update_pose(viewpoint)
                self.profiler.end()


            if self.use_gui and tracking_itr % 2 == 0:
                self.q_main2vis.put(
                    gui_utils.GaussianPacket(
                        current_frame=viewpoint,
                        gtcolor=viewpoint.original_image,
                        gtdepth=viewpoint.depth
                        if not self.monocular
                        else np.zeros((viewpoint.image_height, viewpoint.image_width)),
                    )
                )
        total_tracking_time = time.time() - start_time
        self.profiler.record("tracking_total_time", total_tracking_time)
        # print(f"Tracking time: {total_tracking_time:.3f} seconds")
        
        # Profiling: median depth
        self.profiler.start("tracking_median_depth")
        self.median_depth = get_median_depth(depth, opacity)
        self.profiler.end()
        self._nonkf_prop.record_step(prev_idx, prev_R_snap, prev_T_snap, cur_frame_idx, viewpoint.R, viewpoint.T)
        return render_pkg

    def save_pose_as_json(self, filepath, cam_dict):
        extrinsics = []
        for key, vp in sorted(cam_dict.items()):
            R = vp.R.detach().cpu().numpy().tolist()
            T = vp.T.detach().cpu().numpy()
            # Camera center C = -R^T @ T
            R_np = np.array(R)
            center = (-R_np.T @ T).tolist()

            extrinsics.append({
                "key": key,
                "value": {
                    "rotation": R,
                    "center": center
                }
            })

        with open(filepath, "w") as f:
            json.dump({"extrinsics": extrinsics}, f, indent=4)

    def is_keyframe(
        self,
        cur_frame_idx,
        last_keyframe_idx,
        cur_frame_visibility_filter,
        occ_aware_visibility,
    ):
        kf_translation = self.config["Training"]["kf_translation"]
        kf_min_translation = self.config["Training"]["kf_min_translation"]
        kf_overlap = self.config["Training"]["kf_overlap"]

        curr_frame = self.cameras[cur_frame_idx]
        last_kf = self.cameras[last_keyframe_idx]
        # Exact rigid camera centers C = -R^T @ T (eliminates 6 synchronous torch.linalg.inv calls!)
        c_curr = -(curr_frame.R.T @ curr_frame.T)
        c_last = -(last_kf.R.T @ last_kf.T)
        dist = torch.linalg.vector_norm(c_curr - c_last)
        dist_check = dist > kf_translation * self.median_depth
        dist_check2 = dist > kf_min_translation * self.median_depth

        cur_b = cur_frame_visibility_filter.bool()
        last_b = occ_aware_visibility[last_keyframe_idx].bool()
        union = torch.logical_or(cur_b, last_b).sum()
        intersection = torch.logical_and(cur_b, last_b).sum()
        point_ratio_2 = intersection.float() / union.float().clamp_min(1.0)
        decision = ((point_ratio_2 < kf_overlap) & dist_check2) | dist_check
        return bool(decision.item())

    def add_to_window(
        self, cur_frame_idx, cur_frame_visibility_filter, occ_aware_visibility, window
    ):
        N_dont_touch = 2
        window = [cur_frame_idx] + window
        curr_frame = self.cameras[cur_frame_idx]
        removed_frame = None

        cut_off = (
            self.config["Training"]["kf_cutoff"]
            if "kf_cutoff" in self.config["Training"]
            else 0.4
        )
        if not self.initialized:
            cut_off = 0.4

        # Vectorized Dice overlap over all candidates in ONE sync (eliminates 24 linalg.inv + 21 .item() stalls!)
        if len(window) > N_dont_touch:
            cand_kfs = window[N_dont_touch:]
            cur_b = cur_frame_visibility_filter.bool()
            vis_stack = torch.stack([occ_aware_visibility[kf_idx].bool() for kf_idx in cand_kfs], dim=0)
            inter = torch.logical_and(cur_b.unsqueeze(0), vis_stack).sum(dim=1).float()
            denom = 0.5 * (cur_b.sum().float() + vis_stack.sum(dim=1).float())
            ratios = (inter / denom.clamp_min(1e-6)).cpu().tolist()
            to_remove = [kf_idx for kf_idx, r in zip(cand_kfs, ratios) if r <= cut_off]
            if to_remove:
                removed_frame = to_remove[-1]
                window.remove(removed_frame)

        if len(window) > self.config["Training"]["window_size"]:
            cand_kfs = window[N_dont_touch:]
            n_kfs = len(cand_kfs)
            if n_kfs > 0:
                Rs = torch.stack([self.cameras[kf_idx].R for kf_idx in cand_kfs], dim=0)
                Ts = torch.stack([self.cameras[kf_idx].T for kf_idx in cand_kfs], dim=0)
                centers = -(Rs.transpose(1, 2) @ Ts.unsqueeze(-1)).squeeze(-1)
                c0 = -(curr_frame.R.T @ curr_frame.T)
                d0 = torch.linalg.vector_norm(centers - c0.unsqueeze(0), dim=-1)
                dist_matrix = torch.linalg.vector_norm(centers.unsqueeze(1) - centers.unsqueeze(0), dim=-1)
                mask = ~torch.eye(n_kfs, dtype=torch.bool, device=dist_matrix.device)
                inv_dists_sum = torch.where(mask, 1.0 / (dist_matrix + 1e-6), torch.zeros_like(dist_matrix)).sum(dim=1)
                scores = torch.sqrt(d0) * inv_dists_sum
                idx = int(torch.argmax(scores).item())
                removed_frame = window[N_dont_touch + idx]
                window.remove(removed_frame)

        return window, removed_frame

    def request_keyframe(self, cur_frame_idx, viewpoint, current_window, depthmap):
        opacity_boost = self.config["Dataset"].get("opacity_region_boost", 2.0)
        last_render_opacity_detached = None
        if self.last_render_opacity is not None and opacity_boost != 1.0:
            last_render_opacity_detached = self.last_render_opacity.detach().clone()
        vp_clone = viewpoint.clone_for_backend()
        depth_clone = depthmap.detach().clone() if torch.is_tensor(depthmap) else depthmap
        # Record event AFTER all clones so backend waits for completed payload!
        evt = torch.cuda.Event(enable_timing=False)
        evt.record(torch.cuda.current_stream())
        msg = [
            "keyframe",
            cur_frame_idx,
            vp_clone,
            list(current_window),
            depth_clone,
            last_render_opacity_detached,
            evt,
        ]
        self.backend_queue.put(msg)
        self.requested_keyframe += 1

    def reqeust_mapping(self, cur_frame_idx, viewpoint):
        msg = ["map", cur_frame_idx, viewpoint.clone_for_backend()]
        self.backend_queue.put(msg)

    def request_init(self, cur_frame_idx, viewpoint, depth_map):
        vp_clone = viewpoint.clone_for_backend()
        depth_clone = depth_map.detach().clone() if torch.is_tensor(depth_map) else depth_map
        # Record event AFTER all clones so backend waits for completed payload!
        evt = torch.cuda.Event(enable_timing=False)
        evt.record(torch.cuda.current_stream())
        msg = [
            "init",
            cur_frame_idx,
            vp_clone,
            depth_clone,
            evt,
        ]
        self.backend_queue.put(msg)
        self.requested_init = True

    def sync_backend(self, data):
        cur_s = torch.cuda.current_stream()
        if len(data) >= 5 and data[4] is not None:
            cur_s.wait_event(data[4])
        snap = data[1]
        if snap is not None:
            for attr in ("_xyz", "_cached_cov3D", "_cached_rgb", "_cached_opacity"):
                t = getattr(snap, attr, None)
                if torch.is_tensor(t) and t.is_cuda:
                    t.record_stream(cur_s)
        self.gaussians = snap
        self._map_version += 1
        occ_aware_visibility = data[2]
        for v in occ_aware_visibility.values():
            if torch.is_tensor(v) and v.is_cuda:
                v.record_stream(cur_s)
        keyframes = data[3]
        self.occ_aware_visibility = occ_aware_visibility

        for kf_id, kf_R, kf_T in keyframes:
            if torch.is_tensor(kf_R) and kf_R.is_cuda:
                kf_R.record_stream(cur_s)
            if torch.is_tensor(kf_T) and kf_T.is_cuda:
                kf_T.record_stream(cur_s)
            self.cameras[kf_id].update_RT(kf_R, kf_T)
        if len(keyframes) > 0:
            # Zero-sync GPU trailing propagation online; full float64 Sim(3) closure runs once at end of SLAM
            if self._nonkf_online:
                self._nonkf_prop.propagate_trailing_gpu(self.cameras, self.kf_indices)
            # Only clear tracking velocity history during initialization; steady-state _vel_hist
            # stores immutable tracking-time poses (never BA-mutated), so CV stays warm!
            if not self.initialized:
                self._vel_hist.clear()


    def cleanup(self, cur_frame_idx):
        self.cameras[cur_frame_idx].clean()

    def run(self):
        caller_stream = torch.cuda.current_stream()
        use_fe_stream = (os.environ.get("PANOGS_FAST_ENGINE") == "1")
        if use_fe_stream:
            fe_stream = torch.cuda.Stream(priority=-1)
            fe_stream.wait_stream(caller_stream)
            try:
                with torch.cuda.stream(fe_stream):
                    self._run_inner()
            finally:
                caller_stream.wait_stream(fe_stream)
        else:
            self._run_inner()

    def _run_inner(self):
        # Run from the configured start frame
        cur_frame_idx = self.start_frame
        Log(f"Starting SLAM from frame {cur_frame_idx}")
        
        if not hasattr(self, '_cached_projection_matrix'):
            self._cached_projection_matrix = getProjectionMatrix2(
                znear=0.01,
                zfar=100.0,
                fx=self.dataset.fx,
                fy=self.dataset.fy,
                cx=self.dataset.cx,
                cy=self.dataset.cy,
                W=self.dataset.width,
                H=self.dataset.height,
            ).transpose(0, 1).to(device=self.device)
        projection_matrix = self._cached_projection_matrix
        tic = torch.cuda.Event(enable_timing=True)
        toc = torch.cuda.Event(enable_timing=True)
        busy_evt = getattr(self, "frontend_busy_event", None)
        skip_mid_ate = os.environ.get("PANOGS_SKIP_MID_ATE", "0") == "1"

        while True:
            if self.q_vis2main.empty():
                if self.pause:
                    continue
            else:
                data_vis2main = self.q_vis2main.get()
                self.pause = data_vis2main.flag_pause
                if self.pause:
                    self.backend_queue.put(["pause"])
                    continue
                else:
                    self.backend_queue.put(["unpause"])

            if self.frontend_queue.empty():
                tic.record()
                start_time = time.time()
                if cur_frame_idx >= len(self.dataset.image_paths):
                    if busy_evt is not None:
                        busy_evt.clear()
                    # Drain all in-flight final keyframes cleanly before saving final map
                    drain_deadline = time.time() + 15.0
                    while self.requested_keyframe > 0 and time.time() < drain_deadline:
                        try:
                            data = self.frontend_queue.get(timeout=0.05)
                        except Exception:
                            continue
                        if data[0] == "sync_backend":
                            self.sync_backend(data)
                        elif data[0] == "keyframe":
                            self.sync_backend(data)
                            self.requested_keyframe -= 1
                            Log("backend finished keyframe")
                    if self.requested_keyframe > 0:
                        raise RuntimeError(
                            f"Final backend keyframe drain timed out with {self.requested_keyframe} pending keyframes"
                        )
                    # Final full-trajectory propagation against final BA-converged keyframes
                    self._nonkf_prop.propagate(self.cameras, self.kf_indices, updated_kfs=None)
                    if self.save_results:
                        # Evaluate ATE
                        eval_ate(
                            self.cameras,
                            self.kf_indices,
                            self.save_dir,
                            0,
                            final=True,
                            monocular=self.monocular,
                        )
                        
                        # Save the full TUM-format trajectory
                        Log("Saving full-frame TUM trajectory")
                        from utils.eval_utils import save_trajectory_tum_format, save_trajectory_tum_format_keyframes_only
                        save_trajectory_tum_format(
                            self.cameras, 
                            self.save_dir, 
                            filename="trajectory_all_frames.txt"
                        )
                        
                        # Save the keyframe TUM trajectory
                        Log("Saving keyframe TUM trajectory")
                        save_trajectory_tum_format_keyframes_only(
                            self.cameras,
                            self.kf_indices,
                            self.save_dir,
                            filename="trajectory_keyframes.txt"
                        )
                        
                        # Save the final optimized point cloud
                        Log("Saving final point cloud map")
                        save_gaussians(
                            self.gaussians, self.save_dir, "final", final=True
                        )
                    break

                max_kf_lag = int(os.environ.get("PANOGS_MAX_KF_LAG", "0"))
                kf_lag_wait = (
                    self.initialized
                    and self.requested_keyframe > 0
                    and max_kf_lag > 0
                    and len(self.current_window) > 0
                    and (cur_frame_idx - self.current_window[0]) >= max_kf_lag
                )
                if self.requested_init or (self.single_thread and self.requested_keyframe > 0) or (not self.initialized and self.requested_keyframe > 0) or kf_lag_wait:
                    if busy_evt is not None:
                        busy_evt.clear()
                    try:
                        data = self.frontend_queue.get(timeout=0.005)
                    except Exception:
                        b_err = getattr(getattr(self, "backend_ref", None), "fatal_error", None)
                        if b_err is not None:
                            raise RuntimeError(f"Backend worker failed: {b_err}") from b_err
                        bp = getattr(self, "backend_process", None)
                        if bp is not None and not bp.is_alive():
                            raise RuntimeError("Backend worker exited unexpectedly while frontend was waiting")
                        continue
                    if data[0] == "sync_backend":
                        self.sync_backend(data)
                    elif data[0] == "keyframe":
                        self.sync_backend(data)
                        self.requested_keyframe -= 1
                        Log("backend finished keyframe")
                    elif data[0] == "init":
                        self.sync_backend(data)
                        self.requested_init = False
                    continue
                print("cur_frame_idx : ",cur_frame_idx)

                # Hold busy_evt across the entire active frame cycle (tracking + KF decision + window + publish)
                if busy_evt is not None:
                    busy_evt.set()
                create_kf = False
                try:
                    # Profiling: camera initialization
                    self.profiler.start("camera_init")
                    viewpoint = Camera.init_from_dataset(
                        self.dataset, cur_frame_idx, projection_matrix
                    )
                    self.profiler.end()

                    self.cameras[cur_frame_idx] = viewpoint

                    if self.reset:
                        self.initialize(cur_frame_idx, viewpoint)
                        self.current_window.append(cur_frame_idx)
                        cur_frame_idx += 1
                        continue

                    self.initialized = self.initialized or (
                        len(self.current_window) == self.window_size
                    )

                    # Determine ahead of time whether this frame is provably ineligible for KF creation
                    last_keyframe_idx = self.current_window[0]
                    check_time = (cur_frame_idx - last_keyframe_idx) >= self.kf_interval
                    kf_ineligible = (
                        self.requested_keyframe > 0
                        or (
                            not check_time
                            and (self.single_thread or len(self.current_window) < self.window_size)
                        )
                    )
                    need_render_always = self.use_gui or self.save_render_images or self.save_render_depth
                    fast_kf_defer = (
                        self.initialized
                        and (not kf_ineligible)
                        and (not need_render_always)
                        and os.environ.get("PANOGS_FAST_ENGINE") == "1"
                        and self.monocular
                        and self.gaussians.active_sh_degree == 0
                        and getattr(self.gaussians, "_cached_cov3D", None) is not None
                        and getattr(self, "median_depth", None) is not None
                    )
                    need_final_render = ((not kf_ineligible) and (not fast_kf_defer)) or need_render_always

                    # Tracking
                    self.profiler.start("tracking_total")
                    render_pkg = self.tracking(cur_frame_idx, viewpoint, need_final_render=need_final_render)
                    self.profiler.end()

                    if self.use_gui:
                        self.profiler.start("prepare_gui_data")
                        current_window_dict = {}
                        current_window_dict[self.current_window[0]] = self.current_window[1:]
                        keyframes = [self.cameras[kf_idx] for kf_idx in self.current_window]
                        self.profiler.end()
                        self.profiler.start("gui_communication")
                        self.q_main2vis.put(
                            gui_utils.GaussianPacket(
                                gaussians=clone_obj(self.gaussians),
                                current_frame=viewpoint,
                                keyframes=keyframes,
                                kf_window=current_window_dict,
                            )
                        )
                        self.profiler.end()

                    if kf_ineligible:
                        self.cleanup(cur_frame_idx)
                        cur_frame_idx += 1
                        continue

                    # Profiling: keyframe decision (translation short-circuit skips final render when below min baseline!)
                    self.profiler.start("is_keyframe_check")
                    if fast_kf_defer:
                        last_kf_cam = self.cameras[last_keyframe_idx]
                        c_curr = -(viewpoint.R.T @ viewpoint.T)
                        c_last = -(last_kf_cam.R.T @ last_kf_cam.T)
                        dist = torch.linalg.vector_norm(c_curr - c_last)
                        kf_trans_th = float(self.config["Training"]["kf_translation"]) * self.median_depth
                        kf_min_th = float(self.config["Training"]["kf_min_translation"]) * self.median_depth
                        dc_flags = int(((dist > kf_min_th).long() | ((dist > kf_trans_th).long() << 1)).item())
                        dist_check2 = bool(dc_flags & 1)
                        dist_check = bool(dc_flags & 2)
                        if not dist_check2:
                            self.profiler.end()
                            self.profiler.start("cleanup")
                            self.cleanup(cur_frame_idx)
                            self.profiler.end()
                            cur_frame_idx += 1
                            continue
                        # Render ONCE at the converged pose to collect n_touched / depth / opacity
                        from odgs_gaussian_rasterization import _C
                        from utils.slam_utils import get_lat_weight
                        gt_img_kf = viewpoint.original_image
                        if gt_img_kf.device.type != "cuda":
                            gt_img_kf = gt_img_kf.cuda()
                            viewpoint.original_image = gt_img_kf
                        _, H_kf, W_kf = gt_img_kf.shape
                        lat_kf = get_lat_weight(H_kf, gt_img_kf.device, gt_img_kf.dtype).view(-1).contiguous()
                        pm_kf = (
                            viewpoint.mask.to(device=gt_img_kf.device, dtype=torch.float32).view(H_kf, W_kf).contiguous()
                            if viewpoint.mask is not None
                            else torch.empty(0, device=gt_img_kf.device, dtype=torch.float32)
                        )
                        with torch.no_grad():
                            img_kf, dep_kf, op_kf, nt_kf, _ = _C.fast_tracking_loop(
                                self.gaussians._xyz,
                                self.gaussians._cached_cov3D,
                                self.gaussians._cached_rgb,
                                self.gaussians._cached_opacity,
                                viewpoint.R,
                                viewpoint.T,
                                viewpoint.exposure_a.data,
                                viewpoint.exposure_b.data,
                                gt_img_kf,
                                lat_kf,
                                self.background,
                                pm_kf,
                                int(self._map_version),
                                0.0,
                                0.0,
                                0.0,
                                0,
                                0.0,
                                0,
                                True,
                            )
                            self.last_render_image = img_kf
                            self.last_render_opacity = op_kf
                            self.median_depth = get_median_depth(dep_kf, op_kf)
                        render_pkg = {
                            "render": img_kf,
                            "depth": dep_kf,
                            "opacity": op_kf,
                            "n_touched": nt_kf,
                        }
                        curr_visibility = (nt_kf > 0).long()
                        if dist_check:
                            create_kf = True
                        else:
                            cur_b = curr_visibility.bool()
                            last_b = self.occ_aware_visibility[last_keyframe_idx].bool()
                            union = torch.logical_or(cur_b, last_b).sum()
                            intersection = torch.logical_and(cur_b, last_b).sum()
                            point_ratio = float((intersection.float() / union.float().clamp_min(1.0)).item())
                            create_kf = point_ratio < self.config["Training"]["kf_overlap"]
                        self.profiler.end()
                    else:
                        curr_visibility = (render_pkg["n_touched"] > 0).long()
                        if len(self.current_window) < self.window_size:
                            # Single overlap + distance sync during initialization; honor dist_check immediately
                            # and break monocular single-KF deadlocks deterministically at stall_frames.
                            last_kf_cam = self.cameras[last_keyframe_idx]
                            c_curr = -(viewpoint.R.T @ viewpoint.T)
                            c_last = -(last_kf_cam.R.T @ last_kf_cam.T)
                            dist = torch.linalg.vector_norm(c_curr - c_last)
                            dist_check = dist > self.config["Training"]["kf_translation"] * self.median_depth
                            cur_b = curr_visibility.bool()
                            last_b = self.occ_aware_visibility[last_keyframe_idx].bool()
                            union = torch.logical_or(cur_b, last_b).sum()
                            intersection = torch.logical_and(cur_b, last_b).sum()
                            point_ratio = float((intersection.float() / union.float().clamp_min(1.0)).item())
                            stall_frames = int(os.environ.get("PANOGS_INIT_KF_STALL_FRAMES", "12"))
                            if stall_frames > 0 and (cur_frame_idx - last_keyframe_idx) >= stall_frames:
                                create_kf = True
                            else:
                                create_kf = check_time and (
                                    bool(dist_check.item()) or point_ratio < self.config["Training"]["kf_overlap"]
                                )
                        else:
                            create_kf = self.is_keyframe(
                                cur_frame_idx,
                                last_keyframe_idx,
                                curr_visibility,
                                self.occ_aware_visibility,
                            )
                        self.profiler.end()

                    if self.single_thread:
                        create_kf = check_time and create_kf
                    if create_kf:
                        # Profiling: add to window
                        self.profiler.start("add_to_window")
                        self.current_window, removed = self.add_to_window(
                            cur_frame_idx,
                            curr_visibility,
                            self.occ_aware_visibility,
                            self.current_window,
                        )
                        Log("key_frame_idx: ", cur_frame_idx)
                        Log("current_window: ", self.current_window)
                        self.profiler.end()
                        if self.monocular and not self.initialized and removed is not None:
                            self.reset = True
                            Log(
                                "Keyframes lacks sufficient overlap to initialize the map, resetting."
                            )
                            continue

                        # Profiling: add keyframe
                        self.profiler.start("add_new_keyframe")
                        depth_map = self.add_new_keyframe(
                            cur_frame_idx,
                            depth=render_pkg["depth"],
                            opacity=render_pkg["opacity"],
                            init=False,
                        )
                        self.profiler.end()

                        # Profiling: request keyframe (backend)
                        self.profiler.start("request_keyframe")
                        self.request_keyframe(
                            cur_frame_idx, viewpoint, self.current_window, depth_map
                        )
                        self.profiler.end()
                    else:
                        # Profiling: cleanup
                        self.profiler.start("cleanup")
                        self.cleanup(cur_frame_idx)
                        self.profiler.end()
                    cur_frame_idx += 1
                finally:
                    if busy_evt is not None:
                        busy_evt.clear()

                if (
                    not skip_mid_ate
                    and self.save_results
                    and self.save_trj
                    and create_kf
                    and len(self.kf_indices) % self.save_trj_kf_intv == 0
                ):
                    Log("Evaluating ATE at frame: ", cur_frame_idx)
                    eval_ate(
                        self.cameras,
                        self.kf_indices,
                        self.save_dir,
                        cur_frame_idx,
                        monocular=self.monocular,
                    )
                if self.use_gui:
                    toc.record()
                    torch.cuda.synchronize()
                    if create_kf:
                        # throttle at 3fps only when interactive GUI is attached
                        duration = tic.elapsed_time(toc)
                        time.sleep(max(0.01, 1.0 / 3.0 - duration / 1000))
                
                # Profiling: print stats
                total_frame_time = time.time() - start_time
                self.profiler.record("frame_total", total_frame_time)
                
            else:
                data = self.frontend_queue.get()
                if data[0] == "sync_backend":
                    self.sync_backend(data)

                elif data[0] == "keyframe":
                    self.sync_backend(data)
                    self.requested_keyframe -= 1
                    Log("backend finished keyframe")

                elif data[0] == "init":
                    self.sync_backend(data)
                    self.requested_init = False

                elif data[0] == "stop":
                    Log("Frontend Stopped.")
                    break
