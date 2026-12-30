#pragma once

#include <torch/extension.h>
#include <tuple>
#include <vector>

// Fast zero-sync CUDA-Graph-accelerated tracking loop (16x8 tiles + single-pass warp-reduced backward + fused Adam/SE3).
std::tuple<torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, int>
FastTrackingLoopCUDA(
    const torch::Tensor& means3D,
    const torch::Tensor& cov3D_precomp,
    const torch::Tensor& colors_precomp,
    const torch::Tensor& opacities,
    torch::Tensor R,
    torch::Tensor T,
    torch::Tensor exp_a,
    torch::Tensor exp_b,
    const torch::Tensor& gt_image,
    const torch::Tensor& lat_weight,
    const torch::Tensor& background,
    const torch::Tensor& pixel_mask,
    const int64_t map_version,
    const float lr_trans,
    const float lr_rot,
    const float lr_exp,
    const int num_iters,
    const float early_stop_thresh,
    const int check_every,
    const bool return_final_render = true
);

// Fast zero-sync single-view forward using 16x8 tiles, packed 64-bit keys & overflow-safe replay.
std::tuple<torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, int64_t>
FastRasterizeForwardCUDA(
    const torch::Tensor& background,
    const torch::Tensor& means3D,
    const torch::Tensor& colors_precomp,
    const torch::Tensor& opacities,
    const torch::Tensor& scales,
    const torch::Tensor& rotations,
    const float scale_modifier,
    const torch::Tensor& cov3D_precomp,
    const torch::Tensor& viewmatrix,
    const int image_height,
    const int image_width,
    const torch::Tensor& sh,
    const int degree,
    const torch::Tensor& campos,
    const torch::Tensor& pixel_mask,
    const bool need_backward
);

// Fast single-pass warp-reduced backward matching FastRasterizeForwardCUDA.
std::tuple<torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor>
FastRasterizeBackwardCUDA(
    const int64_t state_id,
    const torch::Tensor& background,
    const torch::Tensor& means3D,
    const torch::Tensor& radii,
    const torch::Tensor& colors_precomp,
    const torch::Tensor& scales,
    const torch::Tensor& rotations,
    const float scale_modifier,
    const torch::Tensor& cov3D_precomp,
    const torch::Tensor& viewmatrix,
    const torch::Tensor& dL_dout_color,
    const torch::Tensor& dL_dout_opacity,
    const torch::Tensor& sh,
    const int degree,
    const torch::Tensor& campos,
    const bool pose_only
);

// InstantGS-style Multi-View Single-Pass Batched Mapping + Fused Mapping Loss + Fused Sparse Adam + Batched KF Adam+SE3.
std::tuple<torch::Tensor, torch::Tensor> FastMultiViewMappingStepCUDA(
    torch::Tensor xyz,               // [P, 3]
    torch::Tensor features_dc,       // [P, 1, 3]
    torch::Tensor opacity_raw,       // [P, 1]
    torch::Tensor scaling_raw,       // [P, 3]
    torch::Tensor rotation_raw,      // [P, 4]
    torch::Tensor m_xyz, torch::Tensor v_xyz,
    torch::Tensor m_dc, torch::Tensor v_dc,
    torch::Tensor m_op, torch::Tensor v_op,
    torch::Tensor m_sc, torch::Tensor v_sc,
    torch::Tensor m_rot, torch::Tensor v_rot,
    torch::Tensor max_radii2D,       // [P]
    torch::Tensor xyz_grad_accum,    // [P, 1]
    torch::Tensor denom,             // [P, 1]
    const int adam_step,
    const float lr_xyz,
    const float lr_dc,
    const float lr_op,
    const float lr_sc,
    const float lr_rot,
    const float lambda_iso,
    const std::vector<torch::Tensor>& gt_images,  // B x [3, H, W] float32 CUDA (zero copy!)
    const torch::Tensor& lat_weight,              // [H] float32 CUDA
    const torch::Tensor& background,              // [3] float32 CUDA
    torch::Tensor Rs,                // [B, 3, 3] float32 CUDA (updated in-place!)
    torch::Tensor Ts,                // [B, 3] float32 CUDA (updated in-place!)
    torch::Tensor exp_a,             // [B] float32 CUDA (updated in-place!)
    torch::Tensor exp_b,             // [B] float32 CUDA (updated in-place!)
    torch::Tensor kf_m,              // [B, 8] float32 CUDA (updated in-place!)
    torch::Tensor kf_v,              // [B, 8] float32 CUDA (updated in-place!)
    torch::Tensor kf_steps,          // [B] int32 CUDA (updated in-place!)
    const torch::Tensor& opt_pose_mask,  // [B] int32 CUDA
    const torch::Tensor& opt_exp_mask,   // [B] int32 CUDA
    const float lr_pose_trans,
    const float lr_pose_rot,
    const float lr_exp,
    const int n_window,
    const bool apply_opt,
    const bool use_exposure,
    const float tile_subsample_prob,
    const uint32_t tile_seed,
    const bool write_visibility = true
);

// Split-View Interruptible Mapping API (exact mathematical equivalence to full B-view step with ~2ms preemption quantum!):
void FastMVMapBeginCUDA(
    const torch::Tensor& xyz,
    const torch::Tensor& features_dc,
    const torch::Tensor& opacity_raw,
    const torch::Tensor& scaling_raw,
    const torch::Tensor& rotation_raw,
    const torch::Tensor& Rs,
    const torch::Tensor& Ts,
    const int total_views
);

void FastMVMapAccumChunkCUDA(
    const torch::Tensor& xyz,
    const int view_start,
    const std::vector<torch::Tensor>& chunk_gt_images,
    const torch::Tensor& lat_weight,
    const torch::Tensor& background,
    const torch::Tensor& exp_a,
    const torch::Tensor& exp_b,
    const torch::Tensor& opt_pose_mask,
    const int n_window,
    const bool apply_opt,
    const bool use_exposure,
    const float tile_subsample_prob,
    const uint32_t tile_seed,
    const bool write_visibility,
    torch::Tensor n_touched_win
);

torch::Tensor FastMVMapFinishCUDA(
    torch::Tensor xyz,
    torch::Tensor features_dc,
    torch::Tensor opacity_raw,
    torch::Tensor scaling_raw,
    torch::Tensor rotation_raw,
    torch::Tensor m_xyz, torch::Tensor v_xyz,
    torch::Tensor m_dc, torch::Tensor v_dc,
    torch::Tensor m_op, torch::Tensor v_op,
    torch::Tensor m_sc, torch::Tensor v_sc,
    torch::Tensor m_rot, torch::Tensor v_rot,
    torch::Tensor max_radii2D,
    torch::Tensor xyz_grad_accum,
    torch::Tensor denom,
    const int adam_step,
    const float lr_xyz,
    const float lr_dc,
    const float lr_op,
    const float lr_sc,
    const float lr_rot,
    const float lambda_iso,
    torch::Tensor Rs,
    torch::Tensor Ts,
    torch::Tensor exp_a,
    torch::Tensor exp_b,
    torch::Tensor kf_m,
    torch::Tensor kf_v,
    torch::Tensor kf_steps,
    const torch::Tensor& opt_pose_mask,
    const torch::Tensor& opt_exp_mask,
    const float lr_pose_trans,
    const float lr_pose_rot,
    const float lr_exp
);
