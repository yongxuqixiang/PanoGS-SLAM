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

#include "spatial.h"
#include "simple_knn.h"
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>

torch::Tensor
distCUDA2(const torch::Tensor& points)
{
  const c10::cuda::CUDAGuard device_guard(points.device());
  const cudaStream_t stream = c10::cuda::getCurrentCUDAStream();
  torch::Tensor pts_c = points.contiguous();
  const int P = int(pts_c.size(0));

  auto float_opts = pts_c.options().dtype(torch::kFloat32);
  torch::Tensor means = torch::empty({P}, float_opts);

  if (P > 0) {
    SimpleKNN::knn(P, reinterpret_cast<float3*>(pts_c.data_ptr<float>()), means.data_ptr<float>(), stream);
  }

  return means;
}
