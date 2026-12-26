/*
 * Copyright (C) 2023, Inria
 * GRAPHDECO research group, https://team.inria.fr/graphdeco
 * All rights reserved.
 *
 * This software is free for non-commercial, research and evaluation use
 * under the terms of the LICENSE.md file.
 *
 * For inquiries contact  george.drettakis@inria.fr
 */

#include <torch/extension.h>
#include "rasterize_points.h"
#include "cuda_rasterizer/fast_engine.h"

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("rasterize_gaussians", &RasterizeGaussiansCUDA);
  namespace py = pybind11;
  m.def("rasterize_gaussians_backward", &RasterizeGaussiansBackwardCUDA,
        py::arg("background"), py::arg("means3D"), py::arg("radii"), py::arg("colors_precomp"),
        py::arg("accum_depth"), py::arg("accum_acc"), py::arg("scales"), py::arg("rotations"),
        py::arg("scale_modifier"), py::arg("cov3D_precomp"), py::arg("viewmatrix"),
        py::arg("dL_dout_color"), py::arg("dL_dout_depth"), py::arg("dL_dout_acc"),
        py::arg("sh"), py::arg("degree"), py::arg("campos"), py::arg("geomBuffer"), py::arg("R"),
        py::arg("binningBuffer"), py::arg("imageBuffer"), py::arg("debug"),
        py::arg("pose_only") = false);
  m.def("mark_visible", &markVisible);
  m.def("fast_tracking_loop", &FastTrackingLoopCUDA,
        py::call_guard<py::gil_scoped_release>(),
        py::arg("means3D"), py::arg("cov3D_precomp"), py::arg("colors_precomp"), py::arg("opacities"),
        py::arg("R"), py::arg("T"), py::arg("exp_a"), py::arg("exp_b"),
        py::arg("gt_image"), py::arg("lat_weight"), py::arg("background"), py::arg("pixel_mask"),
        py::arg("map_version"), py::arg("lr_trans"), py::arg("lr_rot"), py::arg("lr_exp"),
        py::arg("num_iters"), py::arg("early_stop_thresh"), py::arg("check_every"),
        py::arg("return_final_render") = true);
  m.def("fast_rasterize_forward", &FastRasterizeForwardCUDA,
        py::call_guard<py::gil_scoped_release>());
  m.def("fast_rasterize_backward", &FastRasterizeBackwardCUDA,
        py::call_guard<py::gil_scoped_release>());
  m.def("fast_multiview_mapping_step", &FastMultiViewMappingStepCUDA,
        py::call_guard<py::gil_scoped_release>(),
        py::arg("xyz"), py::arg("features_dc"), py::arg("opacity_raw"),
        py::arg("scaling_raw"), py::arg("rotation_raw"),
        py::arg("m_xyz"), py::arg("v_xyz"),
        py::arg("m_dc"), py::arg("v_dc"),
        py::arg("m_op"), py::arg("v_op"),
        py::arg("m_sc"), py::arg("v_sc"),
        py::arg("m_rot"), py::arg("v_rot"),
        py::arg("max_radii2D"), py::arg("xyz_grad_accum"), py::arg("denom"),
        py::arg("adam_step"),
        py::arg("lr_xyz"), py::arg("lr_dc"), py::arg("lr_op"), py::arg("lr_sc"), py::arg("lr_rot"),
        py::arg("lambda_iso"),
        py::arg("gt_images"), py::arg("lat_weight"), py::arg("background"),
        py::arg("Rs"), py::arg("Ts"), py::arg("exp_a"), py::arg("exp_b"),
        py::arg("kf_m"), py::arg("kf_v"), py::arg("kf_steps"),
        py::arg("opt_pose_mask"), py::arg("opt_exp_mask"),
        py::arg("lr_pose_trans"), py::arg("lr_pose_rot"), py::arg("lr_exp"),
        py::arg("n_window"), py::arg("apply_opt"), py::arg("use_exposure"),
        py::arg("tile_subsample_prob"), py::arg("tile_seed"),
        py::arg("write_visibility") = true);
  m.def("fast_mv_map_begin", &FastMVMapBeginCUDA,
        py::call_guard<py::gil_scoped_release>());
  m.def("fast_mv_map_accum_chunk", &FastMVMapAccumChunkCUDA,
        py::call_guard<py::gil_scoped_release>());
  m.def("fast_mv_map_finish", &FastMVMapFinishCUDA,
        py::call_guard<py::gil_scoped_release>());
}
