#
# Copyright (C) 2023, Inria
# GRAPHDECO research group, https://team.inria.fr/graphdeco
# All rights reserved.
#
# This software is free for non-commercial, research and evaluation use 
# under the terms of the LICENSE.md file.
#
# For inquiries contact  george.drettakis@inria.fr
#

from typing import NamedTuple
import os

import torch.nn as nn
import torch
from . import _C


def cpu_deep_copy_tuple(input_tuple):
    copied_tensors = [item.cpu().clone() if isinstance(item, torch.Tensor) else item for item in input_tuple]
    return tuple(copied_tensors)

class _FastRasterizeGaussians(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        means3D,
        means2D,
        sh,
        colors_precomp,
        opacities,
        scales,
        rotations,
        cov3Ds_precomp,
        theta,
        rho,
        pixel_mask,
        raster_settings,
    ):
        need_bwd = any(ctx.needs_input_grad[:10])
        color, depth, opacity, radii, n_touched, sid = _C.fast_rasterize_forward(
            raster_settings.bg,
            means3D,
            colors_precomp,
            opacities,
            scales,
            rotations,
            raster_settings.scale_modifier,
            cov3Ds_precomp,
            raster_settings.viewmatrix,
            raster_settings.image_height,
            raster_settings.image_width,
            sh,
            raster_settings.sh_degree,
            raster_settings.campos,
            pixel_mask,
            need_bwd,
        )
        ctx.raster_settings = raster_settings
        ctx.sid = sid
        ctx.save_for_backward(colors_precomp, means3D, scales, rotations, cov3Ds_precomp, radii, sh)
        empty_f = torch.empty(0, device=means3D.device, dtype=torch.float32)
        return color, depth, empty_f, radii, empty_f, empty_f, empty_f, opacity, n_touched

    @staticmethod
    def backward(ctx, grad_out_color, grad_out_depth, grad_out_acc, _r, _p, _lat, _lon, grad_out_opacity, grad_n_touched):
        raster_settings = ctx.raster_settings
        colors_precomp, means3D, scales, rotations, cov3Ds_precomp, radii, sh = ctx.saved_tensors
        pose_only = (
            os.environ.get("PANOGS_POSE_ONLY") == "1"
            and raster_settings.sh_degree == 0
            and not any(ctx.needs_input_grad[:8])
        )
        grad_color_t = (
            grad_out_color
            if grad_out_color is not None
            else torch.zeros(
                (3, raster_settings.image_height, raster_settings.image_width),
                device=means3D.device,
                dtype=torch.float32,
            )
        )
        grad_opacity_t = (
            grad_out_opacity
            if grad_out_opacity is not None
            else torch.empty(0, device=means3D.device, dtype=torch.float32)
        )
        grad_means2D, grad_colors_precomp, grad_opacities, grad_means3D, grad_cov3Ds_precomp, grad_sh, grad_scales, grad_rotations, grad_tau = _C.fast_rasterize_backward(
            ctx.sid,
            raster_settings.bg,
            means3D,
            radii,
            colors_precomp,
            scales,
            rotations,
            raster_settings.scale_modifier,
            cov3Ds_precomp,
            raster_settings.viewmatrix,
            grad_color_t,
            grad_opacity_t,
            sh,
            raster_settings.sh_degree,
            raster_settings.campos,
            pose_only,
        )
        grad_rho = grad_tau[:3].view(1, -1)
        grad_theta = grad_tau[3:].view(1, -1)
        grads = (
            grad_means3D,
            grad_means2D,
            grad_sh,
            grad_colors_precomp,
            grad_opacities,
            grad_scales,
            grad_rotations,
            grad_cov3Ds_precomp,
            grad_theta,
            grad_rho,
            None,
            None,
        )
        return tuple(grad if needed else None for grad, needed in zip(grads, ctx.needs_input_grad))


def rasterize_gaussians(
    means3D,
    means2D,
    sh,
    colors_precomp,
    opacities,
    scales,
    rotations,
    cov3Ds_precomp,
    theta,
    rho,
    raster_settings,
    pixel_mask=None,
    gaussian_mask=None,
):
    if (
        os.environ.get("PANOGS_FAST_ENGINE") == "1"
        and (gaussian_mask is None or gaussian_mask.numel() == 0)
        and not raster_settings.debug
    ):
        pixel_mask_t = torch.empty(0) if pixel_mask is None else pixel_mask
        need_grad = torch.is_grad_enabled() and any(
            isinstance(t, torch.Tensor) and t.requires_grad
            for t in (
                means3D,
                means2D,
                sh,
                colors_precomp,
                opacities,
                scales,
                rotations,
                cov3Ds_precomp,
                theta,
                rho,
            )
        )
        if not need_grad:
            color, depth, opacity, radii, n_touched, _sid = _C.fast_rasterize_forward(
                raster_settings.bg,
                means3D,
                colors_precomp,
                opacities,
                scales,
                rotations,
                raster_settings.scale_modifier,
                cov3Ds_precomp,
                raster_settings.viewmatrix,
                raster_settings.image_height,
                raster_settings.image_width,
                sh,
                raster_settings.sh_degree,
                raster_settings.campos,
                pixel_mask_t,
                False,
            )
            empty_f = torch.empty(0, device=means3D.device, dtype=torch.float32)
            return color, depth, empty_f, radii, empty_f, empty_f, empty_f, opacity, n_touched
        return _FastRasterizeGaussians.apply(
            means3D,
            means2D,
            sh,
            colors_precomp,
            opacities,
            scales,
            rotations,
            cov3Ds_precomp,
            theta,
            rho,
            pixel_mask_t,
            raster_settings,
        )
    return _RasterizeGaussians.apply(
        means3D,
        means2D,
        sh,
        colors_precomp,
        opacities,
        scales,
        rotations,
        cov3Ds_precomp,
        theta,
        rho,
        torch.empty(0) if pixel_mask is None else pixel_mask,
        torch.empty(0) if gaussian_mask is None else gaussian_mask,
        raster_settings,
    )

class _RasterizeGaussians(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        means3D,
        means2D,
        sh,
        colors_precomp,
        opacities,
        scales,
        rotations,
        cov3Ds_precomp,
        theta,
        rho,
        pixel_mask,
        gaussian_mask,
        raster_settings,
    ):

        # Restructure arguments the way that the C++ lib expects them
        args = (
            raster_settings.bg,
            means3D,
            colors_precomp,
            opacities,
            scales,
            rotations,
            raster_settings.scale_modifier,
            cov3Ds_precomp,
            raster_settings.viewmatrix,
            raster_settings.image_height,
            raster_settings.image_width,
            sh,
            raster_settings.sh_degree,
            raster_settings.campos,
            pixel_mask,
            gaussian_mask,
            raster_settings.prefiltered,
            raster_settings.debug,
        )

        # Invoke C++/CUDA rasterizer
        if raster_settings.debug:
            cpu_args = cpu_deep_copy_tuple(args) # Copy them before they can be corrupted
            try:
                num_rendered, color, depth, acc, radii, psi, lat, lon, geomBuffer, binningBuffer, imgBuffer, opacity, n_touched = _C.rasterize_gaussians(*args)
            except Exception as ex:
                torch.save(cpu_args, "snapshot_fw.dump")
                print("\nAn error occured in forward. Please forward snapshot_fw.dump for debugging.")
                raise ex
        else:
            num_rendered, color, depth, acc, radii, psi, lat, lon, geomBuffer, binningBuffer, imgBuffer, opacity, n_touched = _C.rasterize_gaussians(*args)

        # Keep relevant tensors for backward
        ctx.raster_settings = raster_settings
        ctx.num_rendered = num_rendered
        ctx.save_for_backward(colors_precomp, depth, acc, means3D, scales, rotations, cov3Ds_precomp, radii, sh, geomBuffer, binningBuffer, imgBuffer)
        return color, depth, acc, radii, psi, lat, lon, opacity, n_touched

    @staticmethod
    def backward(ctx, grad_out_color, grad_out_depth, grad_out_acc, _r, _p, _lat, _lon, grad_out_opacity, grad_n_touched):

        # Restore necessary values from context
        num_rendered = ctx.num_rendered
        raster_settings = ctx.raster_settings
        colors_precomp, depth, acc, means3D, scales, rotations, cov3Ds_precomp, radii, sh, geomBuffer, binningBuffer, imgBuffer = ctx.saved_tensors

        # For SH0 the RGB coefficient does not depend on camera pose.
        pose_only = (
            os.environ.get("PANOGS_POSE_ONLY") == "1"
            and raster_settings.sh_degree == 0
            and not any(ctx.needs_input_grad[:8])
        )

        # Restructure args as C++ method expects them
        args = (raster_settings.bg,
                means3D, 
                radii, 
                colors_precomp,
                depth,
                acc,
                scales, 
                rotations, 
                raster_settings.scale_modifier, 
                cov3Ds_precomp, 
                raster_settings.viewmatrix, 
                grad_out_color, 
                grad_out_depth,
                grad_out_acc,
                sh, 
                raster_settings.sh_degree, 
                raster_settings.campos,
                geomBuffer,
                num_rendered,
                binningBuffer,
                imgBuffer,
                raster_settings.debug,
                pose_only)

        # Compute gradients for relevant tensors by invoking backward method
        if raster_settings.debug:
            cpu_args = cpu_deep_copy_tuple(args) # Copy them before they can be corrupted
            try:
                grad_means2D, grad_colors_precomp, grad_opacities, grad_means3D, grad_cov3Ds_precomp, grad_sh, grad_scales, grad_rotations, grad_tau = _C.rasterize_gaussians_backward(*args)
            except Exception as ex:
                torch.save(cpu_args, "snapshot_bw.dump")
                print("\nAn error occured in backward. Writing snapshot_bw.dump for debugging.\n")
                raise ex
        else:
             grad_means2D, grad_colors_precomp, grad_opacities, grad_means3D, grad_cov3Ds_precomp, grad_sh, grad_scales, grad_rotations, grad_tau = _C.rasterize_gaussians_backward(*args)

        grad_tau = torch.sum(grad_tau.view(-1, 6), dim=0)
        grad_rho = grad_tau[:3].view(1, -1)
        grad_theta = grad_tau[3:].view(1, -1)

        grads = (
            grad_means3D,
            grad_means2D,
            grad_sh,
            grad_colors_precomp,
            grad_opacities,
            grad_scales,
            grad_rotations,
            grad_cov3Ds_precomp,
            grad_theta,
            grad_rho,
            None,  # pixel_mask gradient (不需要)
            None,  # gaussian_mask gradient (不需要)
            None,  # raster_settings gradient (不需要)
        )

        return tuple(grad if needed else None for grad, needed in zip(grads, ctx.needs_input_grad))

class GaussianRasterizationSettings(NamedTuple):
    image_height: int
    image_width: int 
    bg : torch.Tensor
    scale_modifier : float
    viewmatrix : torch.Tensor
    sh_degree : int
    campos : torch.Tensor
    prefiltered : bool
    debug : bool

class GaussianRasterizer(nn.Module):
    def __init__(self, raster_settings):
        # print("init rasterizer")
        super().__init__()
        self.raster_settings = raster_settings

    def markVisible(self, positions):
        # Mark visible points (based on frustum culling for camera) with a boolean 
        with torch.no_grad():
            raster_settings = self.raster_settings
            visible = _C.mark_visible(
                positions,
                raster_settings.viewmatrix)
            
        return visible

    def forward(self, means3D, means2D, opacities, shs = None, colors_precomp = None, scales = None, rotations = None, cov3D_precomp = None, theta=None, rho=None, pixel_mask=None, gaussian_mask=None):
        # print("start gs forward")
        
        raster_settings = self.raster_settings

        if (shs is None and colors_precomp is None) or (shs is not None and colors_precomp is not None):
            raise Exception('Please provide excatly one of either SHs or precomputed colors!')
        
        if ((scales is None or rotations is None) and cov3D_precomp is None) or ((scales is not None or rotations is not None) and cov3D_precomp is not None):
            raise Exception('Please provide exactly one of either scale/rotation pair or precomputed 3D covariance!')
        
        if shs is None:
            shs = torch.Tensor([])
        if colors_precomp is None:
            colors_precomp = torch.Tensor([])

        if scales is None:
            scales = torch.Tensor([])
        if rotations is None:
            rotations = torch.Tensor([])
        if cov3D_precomp is None:
            cov3D_precomp = torch.Tensor([])

        # Invoke C++/CUDA rasterization routine
        # outputs = rasterize_gaussians(
        #     means3D,
        #     means2D,
        #     shs,
        #     colors_precomp,
        #     opacities,
        #     scales, 
        #     rotations,
        #     cov3D_precomp,
        #     raster_settings, 
        # )
        # print("Render function returned", len(outputs), "items")

        return rasterize_gaussians(
            means3D,
            means2D,
            shs,
            colors_precomp,
            opacities,
            scales, 
            rotations,
            cov3D_precomp,
            theta,
            rho,
            raster_settings, 
            pixel_mask,
            gaussian_mask if gaussian_mask is not None else torch.empty(0),
        )