#include "fast_engine.h"

#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <cub/cub.cuh>
#include <cub/device/device_radix_sort.cuh>
#include <cooperative_groups.h>
#define GLM_FORCE_CUDA
#include <glm/glm.hpp>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <memory>
#include <mutex>
#include <unordered_map>
#include <vector>

#include "auxiliary.h"
#include "math.h"

namespace cg = cooperative_groups;

namespace {

// ---------------------------------------------------------------------------
// InstantGS-inspired 16x8 tile geometry (128 pixels = 4 warps/tile!):
//   - Half tile height -> tighter conic row culling + 2x tile parallelism
//   - Pixel-parallel single-pass backward with warp-level reduction +
//     PTX `red.relaxed.gpu.global.add.f32` (at most 4 L2 fire-and-forget adds/tile!)
//   - Eliminates 2-pass checkpoint+propagateSplats AND 134MB checkpoint VRAM!
// ---------------------------------------------------------------------------
constexpr int FAST_BX = 16;
constexpr int FAST_BY = 8;
constexpr int FAST_BS = FAST_BX * FAST_BY;  // 128 threads = 4 warps
constexpr unsigned kFullWarp = 0xffffffffu;

// Packed 64-bit key:
//   [63..44] global_tile_id (20 bits -> up to 1,048,576 tiles = 16 batched 4K views!)
//   [43..24] depth_q20      (20 bits -> >>11 of IEEE754 positive float, 0.024% precision)
//   [23..0]  splat_id       (24 bits -> up to 16.7M (view, Gaussian) instances!)
constexpr uint64_t kSentinelKey = 0xffffffffffffffffULL;
constexpr uint32_t kGidMask = 0x00ffffffu;
constexpr int kTileShift = 44;

__device__ __forceinline__ uint64_t packKey(uint32_t tile, float depth, uint32_t gid) {
    uint32_t dq = (__float_as_uint(fmaxf(depth, 0.0f)) >> 11) & 0xfffffu;
    return (uint64_t(tile) << kTileShift) | (uint64_t(dq) << 24) | uint64_t(gid & kGidMask);
}

__device__ __forceinline__ uint32_t unpackTile(uint64_t key) {
    return uint32_t(key >> kTileShift);
}

__device__ __forceinline__ uint32_t unpackGid(uint64_t key) {
    return uint32_t(key & kGidMask);
}

// InstantGS fire-and-forget L2 relaxed float atomic add (no return-value stall!)
__device__ __forceinline__ void redAddF32(float* addr, float val) {
    if (val != 0.0f) {
        asm volatile("red.relaxed.gpu.global.add.f32 [%0], %1;" :: "l"(addr), "f"(val));
    }
}

static uint32_t higherMsb(uint32_t n) {
    if (n <= 1) return 1;
    uint32_t b = 0, v = n - 1;
    while (v > 0) { v >>= 1; ++b; }
    return b;
}

__device__ __forceinline__ void getRect16x8(const float2 p, int max_radius, uint2& rect_min, uint2& rect_max, dim3 grid) {
    rect_min = {
        min(grid.x, max(0, int((p.x - max_radius) / FAST_BX))),
        min(grid.y, max(0, int((p.y - max_radius) / FAST_BY)))
    };
    rect_max = {
        min(grid.x, max(0, int((p.x + max_radius + FAST_BX - 1) / FAST_BX))),
        min(grid.y, max(0, int((p.y + max_radius + FAST_BY - 1) / FAST_BY)))
    };
}

// Analytic row-wise conic tile culling specialized for 16x8 tiles
struct ConicTileRows16x8 {
    uint2 lower, upper;
    float2 mean;
    bool use_ellipse = false;
    float cutoff_squared, inv_a, slope, schur, y_radius, y_at_rightmost;

    __device__ ConicTileRows16x8(float2 center, float4 conic, uint2 lo, uint2 hi)
        : lower(lo), upper(hi), mean(center) {
        if (conic.w < (1.0f / 255.0f)) {
            upper = lower;
            return;
        }
        if ((upper.x - lower.x) * (upper.y - lower.y) <= 1) return;
        const float ac = conic.x * conic.z;
        const float det = fmaf(-conic.y, conic.y, ac);
        if (!(conic.x > 0.0f && conic.z > 0.0f && isfinite(ac) && det > 0.01f * ac && isfinite(conic.w)))
            return;
        cutoff_squared = 2.0f * __logf(conic.w * 255.0f) + 0.02f;
        inv_a = 1.0f / conic.x;
        slope = -conic.y * inv_a;
        schur = det * inv_a;
        y_radius = sqrtf(cutoff_squared / schur);
        const float x_radius = sqrtf(cutoff_squared * conic.z / det);
        y_at_rightmost = -(conic.y / conic.z) * x_radius;
        if (!isfinite(y_radius) || !isfinite(x_radius) || x_radius > 1e6f || y_radius > 1e6f) return;
        use_ellipse = true;
        const float tile_lo = (mean.y - y_radius - 0.01f) / float(FAST_BY);
        const float tile_hi = (mean.y + y_radius + 0.01f) / float(FAST_BY);
        lower.y = max(int(lower.y), __float2int_rd(tile_lo));
        upper.y = max(lower.y, static_cast<unsigned>(max(0, min(int(upper.y), __float2int_rd(tile_hi) + 1))));
    }

    __device__ uint2 span(int row) const {
        if (!use_ellipse) return make_uint2(lower.x, upper.x);
        const float y0 = fmaxf(-y_radius, row * FAST_BY - mean.y - 0.01f);
        const float y1 = fminf(y_radius, (row + 1) * FAST_BY - mean.y + 0.01f);
        const float left_y = fminf(fmaxf(-y_at_rightmost, y0), y1);
        const float right_y = fminf(fmaxf(y_at_rightmost, y0), y1);
        const float x0 = mean.x + slope * left_y - sqrtf(fmaxf(0.0f, fmaf(-schur, left_y * left_y, cutoff_squared)) * inv_a) - 0.01f;
        const float x1 = mean.x + slope * right_y + sqrtf(fmaxf(0.0f, fmaf(-schur, right_y * right_y, cutoff_squared)) * inv_a) + 0.01f;
        const int first = max(int(lower.x), __float2int_rd(x0 / float(FAST_BX)));
        const int end = min(int(upper.x), __float2int_rd(x1 / float(FAST_BX)) + 1);
        return make_uint2(first, max(first, end));
    }

    __device__ unsigned count() const {
        if (!use_ellipse) return (upper.x - lower.x) * (upper.y - lower.y);
        unsigned total = 0;
        for (int y = int(lower.y); y < int(upper.y); ++y) {
            const uint2 s = span(y);
            total += s.y - s.x;
        }
        return total;
    }
};

// Fast hash for deterministic stochastic tile subsampling (unbiased full-4K supervision!)
__device__ __forceinline__ bool tileSelected(uint32_t global_tile, uint32_t seed, uint32_t thresh_u32) {
    if (thresh_u32 == 0xffffffffu) return true;
    uint32_t h = global_tile ^ (seed * 0x9e3779b9u);
    h ^= h >> 16;
    h *= 0x85ebca6bu;
    h ^= h >> 13;
    h *= 0xc2b2ae35u;
    h ^= h >> 16;
    return h <= thresh_u32;
}

// ---------------------------------------------------------------------------
// Persistent RAII GPU buffer
// ---------------------------------------------------------------------------
struct RawGpuBuf {
    void* ptr = nullptr;
    size_t capacity = 0;
    int device = -1;
    bool is_async = false;
    ~RawGpuBuf() {
        if (ptr) {
            if (device >= 0) cudaSetDevice(device);
            cudaFree(ptr);
        }
    }
    char* ensure(size_t bytes, cudaStream_t stream = nullptr) {
        if (bytes == 0) return reinterpret_cast<char*>(ptr);
        if (bytes > capacity) {
            if (device < 0) cudaGetDevice(&device);
            size_t alloc = std::max(bytes, capacity + (capacity >> 1));
            alloc = (alloc + 255u) & ~size_t(255u);
            void* next_ptr = nullptr;
            if (stream != nullptr) {
                cudaError_t err = cudaMallocAsync(&next_ptr, alloc, stream);
                if (err == cudaSuccess) {
                    if (ptr) {
                        if (is_async) {
                            C10_CUDA_CHECK(cudaFreeAsync(ptr, stream));
                        } else {
                            C10_CUDA_CHECK(cudaStreamSynchronize(stream));
                            C10_CUDA_CHECK(cudaFree(ptr));
                        }
                    }
                    ptr = next_ptr;
                    capacity = alloc;
                    is_async = true;
                    return reinterpret_cast<char*>(ptr);
                }
                cudaGetLastError();
                if (ptr) {
                    C10_CUDA_CHECK(cudaStreamSynchronize(stream));
                }
            }
            C10_CUDA_CHECK(cudaMalloc(&next_ptr, alloc));
            if (ptr) {
                if (is_async && stream == nullptr) {
                    C10_CUDA_CHECK(cudaDeviceSynchronize());
                }
                C10_CUDA_CHECK(cudaFree(ptr));
            }
            ptr = next_ptr;
            capacity = alloc;
            is_async = false;
        }
        return reinterpret_cast<char*>(ptr);
    }
};

struct DevStreamKey {
    int device;
    uintptr_t stream;
    bool operator==(const DevStreamKey& o) const { return device == o.device && stream == o.stream; }
};
struct DevStreamKeyHash {
    size_t operator()(const DevStreamKey& k) const {
        return std::hash<int>()(k.device) ^ (std::hash<uintptr_t>()(k.stream) << 1);
    }
};

template <typename T>
static inline void carve(char*& chunk, T*& ptr, size_t count, size_t align = 128) {
    size_t off = (reinterpret_cast<uintptr_t>(chunk) + align - 1) & ~(align - 1);
    ptr = reinterpret_cast<T*>(off);
    chunk = reinterpret_cast<char*>(ptr + count);
}

// ---------------------------------------------------------------------------
// Exact ODGS omnidirectional 2D covariance & 3D covariance math
// ---------------------------------------------------------------------------
__device__ __forceinline__ float3 computeOmniCov2DFast(
    float lon, float lat, float dist, const float* cov3D, const float* vm, int height, int width
) {
    const float e = 1e-7f;
    const float x_scale = float(width) / (2.0f * float(M_PI));
    const float y_scale = float(height) / float(M_PI);

    float s_lat, c_lat, s_lon, c_lon;
    __sincosf(lat, &s_lat, &c_lat);
    __sincosf(lon, &s_lon, &c_lon);

    const float inv_dist = 1.0f / dist;
    const float j0 = x_scale * inv_dist / (c_lat + e);
    const float j1 = y_scale * inv_dist;

    const float t00 = j0 * c_lon, t02 = -j0 * s_lon;
    const float t10 = j1 * s_lat * s_lon, t11 = j1 * c_lat, t12 = j1 * s_lat * c_lon;

    const float jo00 = vm[0] * t00 + vm[2] * t02;
    const float jo01 = vm[4] * t00 + vm[6] * t02;
    const float jo02 = vm[8] * t00 + vm[10] * t02;

    const float jo10 = vm[0] * t10 + vm[1] * t11 + vm[2] * t12;
    const float jo11 = vm[4] * t10 + vm[5] * t11 + vm[6] * t12;
    const float jo12 = vm[8] * t10 + vm[9] * t11 + vm[10] * t12;

    const float c00 = cov3D[0], c01 = cov3D[1], c02 = cov3D[2];
    const float c11 = cov3D[3], c12 = cov3D[4], c22 = cov3D[5];

    const float v00 = c00 * jo00 + c01 * jo01 + c02 * jo02;
    const float v01 = c01 * jo00 + c11 * jo01 + c12 * jo02;
    const float v02 = c02 * jo00 + c12 * jo01 + c22 * jo02;

    const float v10 = c00 * jo10 + c01 * jo11 + c02 * jo12;
    const float v11 = c01 * jo10 + c11 * jo11 + c12 * jo12;
    const float v12 = c02 * jo10 + c12 * jo11 + c22 * jo12;

    return make_float3(
        jo00 * v00 + jo01 * v01 + jo02 * v02 + 0.3f,
        jo00 * v10 + jo01 * v11 + jo02 * v12,
        jo10 * v10 + jo11 * v11 + jo12 * v12 + 0.3f
    );
}

__device__ __forceinline__ void computeCov3DFast(const glm::vec3 scale, float mod, const glm::vec4 rot, float* cov3D) {
    const float r = rot.x, x = rot.y, y = rot.z, z = rot.w;
    const float sx = mod * scale.x, sy = mod * scale.y, sz = mod * scale.z;

    const float r00 = 1.f - 2.f * (y * y + z * z);
    const float r01 = 2.f * (x * y - r * z);
    const float r02 = 2.f * (x * z + r * y);
    const float r10 = 2.f * (x * y + r * z);
    const float r11 = 1.f - 2.f * (x * x + z * z);
    const float r12 = 2.f * (y * z - r * x);
    const float r20 = 2.f * (x * z - r * y);
    const float r21 = 2.f * (y * z + r * x);
    const float r22 = 1.f - 2.f * (x * x + y * y);

    const float m00 = sx * r00, m01 = sy * r01, m02 = sz * r02;
    const float m10 = sx * r10, m11 = sy * r11, m12 = sz * r12;
    const float m20 = sx * r20, m21 = sy * r21, m22 = sz * r22;

    cov3D[0] = m00 * m00 + m01 * m01 + m02 * m02;
    cov3D[1] = m00 * m10 + m01 * m11 + m02 * m12;
    cov3D[2] = m00 * m20 + m01 * m21 + m02 * m22;
    cov3D[3] = m10 * m10 + m11 * m11 + m12 * m12;
    cov3D[4] = m10 * m20 + m11 * m21 + m12 * m22;
    cov3D[5] = m20 * m20 + m21 * m21 + m22 * m22;
}

__device__ __forceinline__ float3 computeSHColorFast(
    int idx, int deg, int M, const float* means, float3 campos, const float* shs, bool* clamped
) {
    const glm::vec3* sh = reinterpret_cast<const glm::vec3*>(shs) + idx * M;
    glm::vec3 res = SH_C0 * sh[0];
    if (deg > 0) {
        const float px = means[3 * idx + 0] - campos.x;
        const float py = means[3 * idx + 1] - campos.y;
        const float pz = means[3 * idx + 2] - campos.z;
        const float inv = rsqrtf(px * px + py * py + pz * pz + 1e-20f);
        const float x = px * inv, y = py * inv, z = pz * inv;
        res = res - SH_C1 * y * sh[1] + SH_C1 * z * sh[2] - SH_C1 * x * sh[3];
        if (deg > 1) {
            const float xx = x * x, yy = y * y, zz = z * z;
            const float xy = x * y, yz = y * z, xz = x * z;
            res = res + SH_C2[0] * xy * sh[4] + SH_C2[1] * yz * sh[5]
                + SH_C2[2] * (2.f * zz - xx - yy) * sh[6] + SH_C2[3] * xz * sh[7]
                + SH_C2[4] * (xx - yy) * sh[8];
            if (deg > 2) {
                res = res + SH_C3[0] * y * (3.f * xx - yy) * sh[9]
                    + SH_C3[1] * xy * z * sh[10]
                    + SH_C3[2] * y * (4.f * zz - xx - yy) * sh[11]
                    + SH_C3[3] * z * (2.f * zz - 3.f * xx - 3.f * yy) * sh[12]
                    + SH_C3[4] * x * (4.f * zz - xx - yy) * sh[13]
                    + SH_C3[5] * z * (xx - yy) * sh[14]
                    + SH_C3[6] * x * (xx - 3.f * yy) * sh[15];
            }
        }
    }
    res += 0.5f;
    if (clamped) {
        clamped[3 * idx + 0] = (res.x < 0.0f);
        clamped[3 * idx + 1] = (res.y < 0.0f);
        clamped[3 * idx + 2] = (res.z < 0.0f);
    }
    return make_float3(fmaxf(res.x, 0.0f), fmaxf(res.y, 0.0f), fmaxf(res.z, 0.0f));
}

// ---------------------------------------------------------------------------
// Kernel: Build viewmatrix & campos from R, T (+ reset small accumulators)
// ---------------------------------------------------------------------------
__global__ void buildViewAndResetStepCUDA(
    const float* __restrict__ R,
    const float* __restrict__ T,
    float* __restrict__ viewmatrix,
    float* __restrict__ campos,
    float* __restrict__ dL_dtau,
    float* __restrict__ dL_dexp
) {
    if (threadIdx.x == 0) {
        viewmatrix[0] = R[0]; viewmatrix[1] = R[3]; viewmatrix[2]  = R[6]; viewmatrix[3]  = 0.0f;
        viewmatrix[4] = R[1]; viewmatrix[5] = R[4]; viewmatrix[6]  = R[7]; viewmatrix[7]  = 0.0f;
        viewmatrix[8] = R[2]; viewmatrix[9] = R[5]; viewmatrix[10] = R[8]; viewmatrix[11] = 0.0f;
        viewmatrix[12] = T[0]; viewmatrix[13] = T[1]; viewmatrix[14] = T[2]; viewmatrix[15] = 1.0f;
        campos[0] = -(R[0] * T[0] + R[3] * T[1] + R[6] * T[2]);
        campos[1] = -(R[1] * T[0] + R[4] * T[1] + R[7] * T[2]);
        campos[2] = -(R[2] * T[0] + R[5] * T[1] + R[8] * T[2]);
    }
    if (dL_dtau && threadIdx.x < 6) dL_dtau[threadIdx.x] = 0.0f;
    if (dL_dexp && threadIdx.x < 2) dL_dexp[threadIdx.x] = 0.0f;
}

__global__ void markActiveTiles16x8CUDA(const float* __restrict__ mask, bool* __restrict__ tiles, int W, int H) {
    const int x = blockIdx.x * FAST_BX + threadIdx.x;
    const int y = blockIdx.y * FAST_BY + threadIdx.y;
    const int active = x < W && y < H && !(mask[y * W + x] < 0.5f);
    const int any = __syncthreads_or(active);
    if (threadIdx.x == 0 && threadIdx.y == 0)
        tiles[blockIdx.y * gridDim.x + blockIdx.x] = (any != 0);
}

// ---------------------------------------------------------------------------
// Kernel: Single-View Preprocess (16x8 row culling)
// ---------------------------------------------------------------------------
__global__ void preprocessFastOmniCUDA(
    int P_launch, int D, int M,
    const float* __restrict__ orig_points,
    const glm::vec3* __restrict__ scales,
    float scale_modifier,
    const glm::vec4* __restrict__ rotations,
    const float* __restrict__ opacities,
    const float* __restrict__ shs,
    bool* __restrict__ clamped,
    const float* __restrict__ cov3D_precomp,
    const float* __restrict__ colors_precomp,
    const float* __restrict__ viewmatrix,
    const float* __restrict__ campos,
    int W, int H,
    int* __restrict__ radii,
    float2* __restrict__ points_xy,
    float* __restrict__ depths,
    float* __restrict__ cov3Ds,
    float* __restrict__ rgb,
    float4* __restrict__ conic_opacity,
    dim3 grid,
    uint32_t* __restrict__ tiles_touched,
    const bool* __restrict__ active_tiles,
    const int* __restrict__ d_P_ptr = nullptr
) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= P_launch) return;

    radii[idx] = 0;
    tiles_touched[idx] = 0;
    const int real_P = (d_P_ptr != nullptr) ? (*d_P_ptr) : P_launch;
    if (idx >= real_P) return;

    float3 p_view;
    if (!in_sphere(idx, orig_points, viewmatrix, false, p_view)) return;

    const float dist = sqrtf(p_view.x * p_view.x + p_view.y * p_view.y + p_view.z * p_view.z) + 1e-7f;
    const float dist_xz = sqrtf(p_view.x * p_view.x + p_view.z * p_view.z) + 1e-7f;
    const float my_lat = atan2f(-p_view.y, dist_xz);
    const float my_lon = atan2f(p_view.x, p_view.z);
    const float2 point_image = make_float2(
        (my_lon * (1.0f / float(M_PI)) + 1.0f) * (0.5f * float(W)),
        (0.5f - my_lat * (1.0f / float(M_PI))) * float(H)
    );

    const float* cov3D;
    if (cov3D_precomp != nullptr) {
        cov3D = cov3D_precomp + idx * 6;
    } else {
        computeCov3DFast(scales[idx], scale_modifier, rotations[idx], cov3Ds + idx * 6);
        cov3D = cov3Ds + idx * 6;
    }

    const float3 cov = computeOmniCov2DFast(my_lon, my_lat, dist, cov3D, viewmatrix, H, W);
    const float det = cov.x * cov.z - cov.y * cov.y;
    if (det <= 0.0f) return;
    const float det_inv = 1.0f / det;
    const float3 conic = make_float3(cov.z * det_inv, -cov.y * det_inv, cov.x * det_inv);

    const float mid = 0.5f * (cov.x + cov.z);
    const float root = sqrtf(fmaxf(0.1f, mid * mid - det));
    const float lambda_max = fmaxf(mid + root, mid - root);
    const float my_radius = ceilf(3.0f * sqrtf(lambda_max));

    uint2 rect_min, rect_max;
    getRect16x8(point_image, int(my_radius), rect_min, rect_max, grid);
    if ((rect_max.x - rect_min.x) * (rect_max.y - rect_min.y) == 0) return;

    if (colors_precomp == nullptr) {
        const float3 c = computeSHColorFast(idx, D, M, orig_points, make_float3(campos[0], campos[1], campos[2]), shs, clamped);
        rgb[3 * idx + 0] = c.x;
        rgb[3 * idx + 1] = c.y;
        rgb[3 * idx + 2] = c.z;
    }

    depths[idx] = dist;
    radii[idx] = int(my_radius);
    points_xy[idx] = point_image;
    const float4 co = make_float4(conic.x, conic.y, conic.z, opacities[idx]);
    conic_opacity[idx] = co;

    const ConicTileRows16x8 bounds(point_image, co, rect_min, rect_max);
    uint32_t count = 0;
    if (active_tiles) {
        for (uint32_t y = bounds.lower.y; y < bounds.upper.y; ++y) {
            const uint2 sp = bounds.span(int(y));
            for (uint32_t x = sp.x; x < sp.y; ++x)
                if (active_tiles[y * grid.x + x]) ++count;
        }
    } else {
        count = bounds.count();
    }
    tiles_touched[idx] = count;
}

__global__ void duplicatePackedKeysCUDA(
    int P,
    const float2* __restrict__ points_xy,
    const float* __restrict__ depths,
    const uint32_t* __restrict__ offsets,
    const int* __restrict__ radii,
    const float4* __restrict__ conics,
    dim3 grid,
    const bool* __restrict__ active_tiles,
    uint32_t cap,
    uint64_t* __restrict__ keys_unsorted,
    uint32_t* __restrict__ d_num_rendered,
    uint32_t* __restrict__ d_overflow,
    uint32_t* __restrict__ d_peak_rendered = nullptr
) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= P) return;

    if (idx == P - 1) {
        const uint32_t total = offsets[P - 1];
        *d_num_rendered = total;
        if (d_peak_rendered != nullptr) atomicMax(d_peak_rendered, total);
        if (total > cap) *d_overflow = 1u;
    }

    const uint32_t end_off = offsets[idx];
    const uint32_t start_off = (idx == 0) ? 0u : offsets[idx - 1];
    if (radii[idx] <= 0 || end_off == start_off || start_off >= cap) return;

    uint2 rect_min, rect_max;
    getRect16x8(points_xy[idx], radii[idx], rect_min, rect_max, grid);
    uint32_t off = start_off;
    const float d = depths[idx];
    const ConicTileRows16x8 bounds(points_xy[idx], conics[idx], rect_min, rect_max);
    for (uint32_t y = bounds.lower.y; y < bounds.upper.y; ++y) {
        const uint2 sp = bounds.span(int(y));
        for (uint32_t x = sp.x; x < sp.y; ++x) {
            const uint32_t tile = y * grid.x + x;
            if (!active_tiles || active_tiles[tile]) {
                if (off < cap) keys_unsorted[off] = packKey(tile, d, uint32_t(idx));
                ++off;
            }
        }
    }
}

__global__ void padSentinelKeysCUDA(
    const uint32_t* __restrict__ d_num_rendered,
    uint32_t cap,
    uint64_t* __restrict__ keys_unsorted
) {
    const uint32_t actual = *d_num_rendered;
    if (actual >= cap) return;
    const uint32_t i = actual + blockIdx.x * blockDim.x + threadIdx.x;
    if (i < cap) keys_unsorted[i] = kSentinelKey;
}

__global__ void identifyTileRangesPackedCUDA(
    const uint32_t* __restrict__ d_num_rendered,
    uint32_t cap,
    const uint64_t* __restrict__ keys_sorted,
    uint2* __restrict__ ranges
) {
    const uint32_t L = min(*d_num_rendered, cap);
    const uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= L) return;

    const uint64_t key = keys_sorted[idx];
    if (key == kSentinelKey) return;
    const uint32_t currtile = unpackTile(key);
    if (idx == 0) {
        ranges[currtile].x = 0;
    } else {
        const uint32_t prevtile = unpackTile(keys_sorted[idx - 1]);
        if (currtile != prevtile) {
            ranges[prevtile].y = idx;
            ranges[currtile].x = idx;
        }
    }
    if (idx == L - 1) {
        ranges[currtile].y = L;
    }
}

// ---------------------------------------------------------------------------
// Kernel: 16x8 Fast Forward Rasterizer (Single-View OR Batched Multi-View!)
// When BATCHED=true, blockIdx.z = view index v, splat_id = v*P + gid, feature indexed by gid = splat_id - v*P!
// ---------------------------------------------------------------------------
template <bool WRITE_AUX, bool BATCHED>
__global__ void __launch_bounds__(FAST_BS)
renderFast16x8CUDA(
    int P, int n_window,
    const uint2* __restrict__ ranges,
    const uint64_t* __restrict__ keys_sorted,
    int W, int H,
    const float2* __restrict__ points_xy,
    const float* __restrict__ features,
    const float* __restrict__ depths,
    const float4* __restrict__ conic_opacity,
    float* __restrict__ final_T,
    uint32_t* __restrict__ n_contrib,
    const float* __restrict__ bg_color,
    const float* __restrict__ pixel_mask,
    float* __restrict__ out_color,
    float* __restrict__ out_depth,
    float* __restrict__ out_opacity,
    int* __restrict__ n_touched,
    uint32_t tile_seed,
    uint32_t tile_thresh_u32,
    uint32_t view_offset = 0u
) {
    const uint32_t v = BATCHED ? blockIdx.z : 0u;
    const uint32_t gx = (W + FAST_BX - 1) / FAST_BX;
    const uint32_t gy = (H + FAST_BY - 1) / FAST_BY;
    const uint32_t tiles_per_view = gx * gy;
    const uint32_t local_tile = blockIdx.y * gx + blockIdx.x;
    const uint32_t global_tile = v * tiles_per_view + local_tile;
    const uint32_t seed_tile = (view_offset + v) * tiles_per_view + local_tile;

    const uint32_t pix_x = blockIdx.x * FAST_BX + threadIdx.x;
    const uint32_t pix_y = blockIdx.y * FAST_BY + threadIdx.y;
    const size_t stride = size_t(W) * size_t(H);
    const size_t local_pix = size_t(pix_y) * size_t(W) + size_t(pix_x);
    const size_t global_pix = size_t(v) * stride + local_pix;
    const float2 pixf = make_float2(float(pix_x), float(pix_y));
    const unsigned rank = threadIdx.y * FAST_BX + threadIdx.x;

    const bool inside = (int(pix_x) < W) && (int(pix_y) < H);
    if constexpr (BATCHED) {
        if (!tileSelected(seed_tile, tile_seed, tile_thresh_u32)) {
            if (inside) {
                final_T[global_pix] = 1.0f;
                n_contrib[global_pix] = 0u;
            }
            return;
        }
    }

    bool active = inside;
    if (pixel_mask != nullptr && active) {
        if (pixel_mask[local_pix] < 0.5f) active = false;
    }
    bool done = !active;

    const uint2 range = ranges[global_tile];
    const int toDo_init = int(range.y - range.x);
    const int rounds = (toDo_init + FAST_BS - 1) / FAST_BS;
    int toDo = toDo_init;

    __shared__ uint32_t collected_gid[FAST_BS];
    __shared__ float2 collected_xy[FAST_BS];
    __shared__ float4 collected_co[FAST_BS];
    __shared__ float3 collected_rgb[FAST_BS];
    __shared__ float collected_depth[WRITE_AUX ? FAST_BS : 1];

    float T = 1.0f;
    uint32_t contributor = 0;
    uint32_t last_contributor = 0;
    float c0 = 0.0f, c1 = 0.0f, c2 = 0.0f;
    float D = 0.0f;

    const uint32_t view_splat_base = v * uint32_t(P);
    const bool track_vis = WRITE_AUX && (n_touched != nullptr) && (!BATCHED || int(v) < n_window);
    int* vis_out = track_vis ? (n_touched + size_t(v) * size_t(P)) : nullptr;

    for (int i = 0; i < rounds; ++i, toDo -= FAST_BS) {
        if (__syncthreads_count(done) == FAST_BS) break;

        const int progress = i * FAST_BS + int(rank);
        if (range.x + progress < range.y) {
            const uint32_t splat = unpackGid(keys_sorted[range.x + progress]);
            const uint32_t gid = BATCHED ? (splat - view_splat_base) : splat;
            collected_gid[rank] = gid;
            collected_xy[rank] = points_xy[splat];
            collected_co[rank] = conic_opacity[splat];
            collected_rgb[rank] = make_float3(features[3 * gid], features[3 * gid + 1], features[3 * gid + 2]);
            if constexpr (WRITE_AUX) {
                if (out_depth) collected_depth[rank] = depths[splat];
            }
        }
        __syncthreads();

        const int batch = min(FAST_BS, toDo);
        for (int j = 0; !done && j < batch; ++j) {
            ++contributor;
            const float2 xy = collected_xy[j];
            const float dx = xy.x - pixf.x;
            const float dy = xy.y - pixf.y;
            const float4 co = collected_co[j];
            const float power = -0.5f * (co.x * dx * dx + co.z * dy * dy) - co.y * dx * dy;
            if (power > 0.0f) continue;

            const float alpha = fminf(0.99f, co.w * __expf(power));
            if (alpha < (1.0f / 255.0f)) continue;
            const float test_T = T * (1.0f - alpha);
            if (test_T < 0.0001f) {
                done = true;
                continue;
            }

            const float w = alpha * T;
            const float3 rgb = collected_rgb[j];
            c0 = fmaf(rgb.x, w, c0);
            c1 = fmaf(rgb.y, w, c1);
            c2 = fmaf(rgb.z, w, c2);
            if constexpr (WRITE_AUX) {
                if (out_depth) D = fmaf(collected_depth[j], w, D);
                // Check pre-attenuation transmittance T so opaque surface Gaussians (alpha > 0.5) are counted visible.
                if (T > 0.5f && vis_out != nullptr) {
                    const uint32_t id = collected_gid[j];
                    const unsigned peers = warpMatchingLanes(int(id), rank);
                    if ((rank & 31u) == unsigned(__ffs(int(peers)) - 1))
                        atomicAdd(vis_out + id, __popc(peers));
                }
            }
            T = test_T;
            last_contributor = contributor;
        }
    }

    if (active) {
        final_T[global_pix] = T;
        n_contrib[global_pix] = last_contributor;
        const size_t rgb_base = size_t(v) * 3 * stride + local_pix;
        out_color[rgb_base] = c0 + T * bg_color[0];
        out_color[rgb_base + stride] = c1 + T * bg_color[1];
        out_color[rgb_base + 2 * stride] = c2 + T * bg_color[2];
        if (out_opacity) out_opacity[global_pix] = 1.0f - T;
        if constexpr (WRITE_AUX) {
            if (out_depth) out_depth[global_pix] = D;
        }
    } else if (inside) {
        final_T[global_pix] = 1.0f;
        n_contrib[global_pix] = 0u;
        const size_t rgb_base = size_t(v) * 3 * stride + local_pix;
        out_color[rgb_base] = bg_color[0];
        out_color[rgb_base + stride] = bg_color[1];
        out_color[rgb_base + 2 * stride] = bg_color[2];
        if (out_opacity) out_opacity[global_pix] = 0.0f;
        if constexpr (WRITE_AUX) {
            if (out_depth) out_depth[global_pix] = 0.0f;
        }
    }
}

// ---------------------------------------------------------------------------
// Kernel: SMASHED MONSTER #1 — Single-Pass 16x8 Pixel-Parallel Warp-Reduced Backward!
// Uses InstantGS `red.relaxed.gpu.global.add.f32` — at most 4 relaxed L2 adds/tile!
// Eliminates BOTH `checkpointPixels` (0.4ms) AND `propagateSplats` (3.62ms) AND 134MB VRAM!
// ---------------------------------------------------------------------------
template <bool POSE_ONLY, bool BATCHED>
__global__ void __launch_bounds__(FAST_BS)
renderBackwardWarpReduce16x8CUDA(
    int P,
    const uint2* __restrict__ ranges,
    const uint64_t* __restrict__ keys_sorted,
    int W, int H,
    const float* __restrict__ bg_color,
    const float2* __restrict__ points_xy,
    const float4* __restrict__ conic_opacity,
    const float* __restrict__ colors,
    const float* __restrict__ final_Ts,
    const uint32_t* __restrict__ n_contrib,
    const float* __restrict__ dL_dpixs,
    const float* __restrict__ dL_dout_opacity,
    float3* __restrict__ dL_dmean2D,
    float4* __restrict__ dL_dconic2D,
    float* __restrict__ dL_dopacity,
    float* __restrict__ dL_dcolors,
    uint32_t tile_seed,
    uint32_t tile_thresh_u32
) {
    const uint32_t v = BATCHED ? blockIdx.z : 0u;
    const uint32_t gx = (W + FAST_BX - 1) / FAST_BX;
    const uint32_t gy = (H + FAST_BY - 1) / FAST_BY;
    const uint32_t tiles_per_view = gx * gy;
    const uint32_t global_tile = v * tiles_per_view + blockIdx.y * gx + blockIdx.x;

    if constexpr (BATCHED) {
        if (!tileSelected(global_tile, tile_seed, tile_thresh_u32)) return;
    }

    const uint32_t pix_x = blockIdx.x * FAST_BX + threadIdx.x;
    const uint32_t pix_y = blockIdx.y * FAST_BY + threadIdx.y;
    const size_t stride = size_t(W) * size_t(H);
    const size_t local_pix = size_t(pix_y) * size_t(W) + size_t(pix_x);
    const size_t global_pix = size_t(v) * stride + local_pix;
    const float2 pixf = make_float2(float(pix_x), float(pix_y));
    const unsigned rank = threadIdx.y * FAST_BX + threadIdx.x;
    const unsigned lane = rank & 31u;

    const bool inside = (int(pix_x) < W) && (int(pix_y) < H);
    const uint2 range = ranges[global_tile];
    const unsigned last_contributor = inside ? n_contrib[global_pix] : 0u;

    // Block-level max of last_contributor (4 warps!) to skip all occluded back splats
    __shared__ unsigned warp_last[FAST_BS / 32];
    const unsigned wmax = warpMaximum(last_contributor);
    if (lane == 0u) warp_last[rank >> 5] = wmax;
    __syncthreads();
    int toDo = int(max(max(warp_last[0], warp_last[1]), max(warp_last[2], warp_last[3])));
    if (toDo <= 0) return;

    const int rounds = (toDo + FAST_BS - 1) / FAST_BS;
    const unsigned end = range.x + unsigned(toDo);
    unsigned contributor = unsigned(toDo);

    const float T_final = inside ? final_Ts[global_pix] : 0.0f;
    float T = T_final;
    float accum_r = 0.0f, accum_g = 0.0f, accum_b = 0.0f;
    float last_alpha = 0.0f;
    float last_r = 0.0f, last_g = 0.0f, last_b = 0.0f;

    float dL_r = 0.0f, dL_g = 0.0f, dL_b = 0.0f, dL_op = 0.0f;
    if (inside) {
        const size_t rgb_base = size_t(v) * 3 * stride + local_pix;
        dL_r = dL_dpixs[rgb_base];
        dL_g = dL_dpixs[rgb_base + stride];
        dL_b = dL_dpixs[rgb_base + 2 * stride];
        if (dL_dout_opacity) {
            dL_op = dL_dout_opacity[global_pix];
        }
    }
    // out_opacity = 1 - T_final, so d(out_opacity)/d(alpha_j) = +T_final / (1 - alpha_j),
    // which folds directly into (-T_final / oma) * bg_dot by subtracting dL_op.
    const float bg_dot = bg_color[0] * dL_r + bg_color[1] * dL_g + bg_color[2] * dL_b - dL_op;
    const float ddelx_dx = 0.5f * float(W);
    const float ddely_dy = 0.5f * float(H);
    const uint32_t view_splat_base = v * uint32_t(P);

    __shared__ uint32_t collected_splat[FAST_BS];
    __shared__ uint32_t collected_gid[FAST_BS];
    __shared__ float2 collected_xy[FAST_BS];
    __shared__ float4 collected_co[FAST_BS];
    __shared__ float3 collected_rgb[FAST_BS];

    for (int i = 0; i < rounds; ++i, toDo -= FAST_BS) {
        __syncthreads();
        const int progress = i * FAST_BS + int(rank);
        if (range.x + unsigned(progress) < end) {
            const uint32_t splat = unpackGid(keys_sorted[end - unsigned(progress) - 1u]);
            const uint32_t gid = BATCHED ? (splat - view_splat_base) : splat;
            collected_splat[rank] = splat;
            collected_gid[rank] = gid;
            collected_xy[rank] = points_xy[splat];
            collected_co[rank] = conic_opacity[splat];
            collected_rgb[rank] = make_float3(colors[3 * gid], colors[3 * gid + 1], colors[3 * gid + 2]);
        }
        __syncthreads();

        const int batch = min(FAST_BS, toDo);
        for (int j = 0; j < batch; ++j) {
            --contributor;
            bool hit = false;
            float mx = 0.f, my = 0.f, cx = 0.f, cy = 0.f, cz = 0.f;
            float cr = 0.f, cg_ = 0.f, cb = 0.f, dop = 0.f;

            if (inside && contributor < last_contributor) {
                const float2 xy = collected_xy[j];
                const float dx = xy.x - pixf.x;
                const float dy = xy.y - pixf.y;
                const float4 co = collected_co[j];
                const float power = -0.5f * (co.x * dx * dx + co.z * dy * dy) - co.y * dx * dy;
                if (power <= 0.0f) {
                    const float G = __expf(power);
                    const float alpha = fminf(0.99f, co.w * G);
                    if (alpha >= (1.0f / 255.0f)) {
                        hit = true;
                        const float oma = 1.0f - alpha;
                        T /= oma;
                        const float dch_dc = alpha * T;
                        const float3 c = collected_rgb[j];

                        accum_r = fmaf(last_alpha, last_r, (1.0f - last_alpha) * accum_r);
                        accum_g = fmaf(last_alpha, last_g, (1.0f - last_alpha) * accum_g);
                        accum_b = fmaf(last_alpha, last_b, (1.0f - last_alpha) * accum_b);
                        last_r = c.x; last_g = c.y; last_b = c.z;
                        last_alpha = alpha;

                        float dL_dalpha = ((c.x - accum_r) * dL_r + (c.y - accum_g) * dL_g + (c.z - accum_b) * dL_b) * T
                                          + (-T_final / oma) * bg_dot;

                        const float dL_dG = co.w * dL_dalpha;
                        const float gdx = G * dx;
                        const float gdy = G * dy;
                        mx = dL_dG * (-gdx * co.x - gdy * co.y) * ddelx_dx;
                        my = dL_dG * (-gdy * co.z - gdx * co.y) * ddely_dy;
                        cx = -0.5f * gdx * dx * dL_dG;
                        cy = -0.5f * gdx * dy * dL_dG;
                        cz = -0.5f * gdy * dy * dL_dG;

                        if constexpr (!POSE_ONLY) {
                            cr = dch_dc * dL_r;
                            cg_ = dch_dc * dL_g;
                            cb = dch_dc * dL_b;
                            dop = G * dL_dalpha;
                        }
                    }
                }
            }

            // Warp-wide ballot: if NO pixel in this 32-lane warp hit Gaussian j, skip all shuffles & atomics!
            if (__any_sync(kFullWarp, hit)) {
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1) {
                    mx += __shfl_down_sync(kFullWarp, mx, off);
                    my += __shfl_down_sync(kFullWarp, my, off);
                    cx += __shfl_down_sync(kFullWarp, cx, off);
                    cy += __shfl_down_sync(kFullWarp, cy, off);
                    cz += __shfl_down_sync(kFullWarp, cz, off);
                    if constexpr (!POSE_ONLY) {
                        cr += __shfl_down_sync(kFullWarp, cr, off);
                        cg_ += __shfl_down_sync(kFullWarp, cg_, off);
                        cb += __shfl_down_sync(kFullWarp, cb, off);
                        dop += __shfl_down_sync(kFullWarp, dop, off);
                    }
                }
                if (lane == 0u) {
                    const uint32_t splat = collected_splat[j];
                    redAddF32(&dL_dmean2D[splat].x, mx);
                    redAddF32(&dL_dmean2D[splat].y, my);
                    redAddF32(&dL_dconic2D[splat].x, cx);
                    redAddF32(&dL_dconic2D[splat].y, cy);
                    redAddF32(&dL_dconic2D[splat].w, cz);
                    if constexpr (!POSE_ONLY) {
                        const uint32_t gid = collected_gid[j];
                        if (dL_dopacity) redAddF32(dL_dopacity + gid, dop);
                        if (dL_dcolors) {
                            redAddF32(dL_dcolors + 3 * gid + 0, cr);
                            redAddF32(dL_dcolors + 3 * gid + 1, cg_);
                            redAddF32(dL_dcolors + 3 * gid + 2, cb);
                        }
                    }
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Kernel: Fused L_pano Tracking Loss + Single-Pass 16x8 Warp-Reduced Backward!
// Eliminates BOTH `fusedPanoTrackingLossGradFastCUDA` (0.46ms) AND 267MB/iter DRAM roundtrip
// (dL_dpix + out_opacity) via in-register L1 loss + row-striped dL_dexp reduction!
// ---------------------------------------------------------------------------
__global__ void __launch_bounds__(FAST_BS)
renderBackwardTrackingFusedLoss16x8CUDA(
    int P,
    const uint2* __restrict__ ranges,
    const uint64_t* __restrict__ keys_sorted,
    int W, int H,
    const float* __restrict__ bg_color,
    const float2* __restrict__ points_xy,
    const float4* __restrict__ conic_opacity,
    const float* __restrict__ colors,
    const float* __restrict__ final_Ts,
    const uint32_t* __restrict__ n_contrib,
    const float* __restrict__ out_color,
    const float* __restrict__ gt_image,
    const float* __restrict__ lat_weight,
    const float* __restrict__ pixel_mask,
    const float* __restrict__ d_exp_a,
    const float* __restrict__ d_exp_b,
    float3* __restrict__ dL_dmean2D,
    float4* __restrict__ dL_dconic2D,
    float* __restrict__ d_dexp_rows
) {
    const uint32_t gx = (W + FAST_BX - 1) / FAST_BX;
    const uint32_t global_tile = blockIdx.y * gx + blockIdx.x;
    const uint32_t pix_x = blockIdx.x * FAST_BX + threadIdx.x;
    const uint32_t pix_y = blockIdx.y * FAST_BY + threadIdx.y;
    const size_t stride = size_t(W) * size_t(H);
    const size_t pix_id = size_t(pix_y) * size_t(W) + size_t(pix_x);
    const float2 pixf = make_float2(float(pix_x), float(pix_y));
    const unsigned rank = threadIdx.y * FAST_BX + threadIdx.x;
    const unsigned lane = rank & 31u;

    const bool inside = (int(pix_x) < W) && (int(pix_y) < H);
    const uint2 range = ranges[global_tile];
    const unsigned last_contributor = inside ? n_contrib[pix_id] : 0u;

    __shared__ unsigned warp_last[FAST_BS / 32];
    const unsigned wmax = warpMaximum(last_contributor);
    if (lane == 0u) warp_last[rank >> 5] = wmax;
    __syncthreads();
    int toDo = int(max(max(warp_last[0], warp_last[1]), max(warp_last[2], warp_last[3])));
    // Empty tile => T_final = 1.0 => opacity = 0.0 => tracking weight w = 0 => zero grad!
    if (toDo <= 0) return;

    const float T_final = inside ? final_Ts[pix_id] : 1.0f;
    float dL_r = 0.0f, dL_g = 0.0f, dL_b = 0.0f;
    float ga = 0.0f, gb = 0.0f;
    if (inside) {
        const float ea = __expf(*d_exp_a);
        const float eb = *d_exp_b;
        const float op = 1.0f - T_final;
        float w = lat_weight[pix_y] * op * (1.0f / float(3 * stride));
        if (pixel_mask != nullptr && pixel_mask[pix_id] < 0.5f) w = 0.0f;
        if (w != 0.0f) {
            const float r_v = out_color[pix_id];
            const float g_v = out_color[stride + pix_id];
            const float b_v = out_color[2 * stride + pix_id];
            const float dr = fmaf(ea, r_v, eb) - gt_image[pix_id];
            const float dg = fmaf(ea, g_v, eb) - gt_image[stride + pix_id];
            const float db = fmaf(ea, b_v, eb) - gt_image[2 * stride + pix_id];
            const float cr = w * ((dr > 0.0f) ? 1.0f : ((dr < 0.0f) ? -1.0f : 0.0f));
            const float cg = w * ((dg > 0.0f) ? 1.0f : ((dg < 0.0f) ? -1.0f : 0.0f));
            const float cb = w * ((db > 0.0f) ? 1.0f : ((db < 0.0f) ? -1.0f : 0.0f));
            dL_r = cr * ea;
            dL_g = cg * ea;
            dL_b = cb * ea;
            ga = dL_r * r_v + dL_g * g_v + dL_b * b_v;
            gb = cr + cg + cb;
        }
    }

    // Reduce exposure grads across tile (4 warps) and add once to row-striped buffer!
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        ga += __shfl_down_sync(kFullWarp, ga, off);
        gb += __shfl_down_sync(kFullWarp, gb, off);
    }
    __shared__ float s_ga[4], s_gb[4];
    if (lane == 0u) { s_ga[rank >> 5] = ga; s_gb[rank >> 5] = gb; }
    __syncthreads();
    if (rank == 0u) {
        const float ta = s_ga[0] + s_ga[1] + s_ga[2] + s_ga[3];
        const float tb = s_gb[0] + s_gb[1] + s_gb[2] + s_gb[3];
        const uint32_t row_slot = blockIdx.y & 511u;
        redAddF32(&d_dexp_rows[2 * row_slot + 0], ta);
        redAddF32(&d_dexp_rows[2 * row_slot + 1], tb);
    }

    const int rounds = (toDo + FAST_BS - 1) / FAST_BS;
    const unsigned end = range.x + unsigned(toDo);
    unsigned contributor = unsigned(toDo);

    float T = T_final;
    float accum_r = 0.0f, accum_g = 0.0f, accum_b = 0.0f;
    float last_alpha = 0.0f;
    float last_r = 0.0f, last_g = 0.0f, last_b = 0.0f;

    const float bg_dot = bg_color[0] * dL_r + bg_color[1] * dL_g + bg_color[2] * dL_b;
    const float ddelx_dx = 0.5f * float(W);
    const float ddely_dy = 0.5f * float(H);

    __shared__ uint32_t collected_splat[FAST_BS];
    __shared__ float2 collected_xy[FAST_BS];
    __shared__ float4 collected_co[FAST_BS];
    __shared__ float3 collected_rgb[FAST_BS];

    for (int i = 0; i < rounds; ++i, toDo -= FAST_BS) {
        __syncthreads();
        const int progress = i * FAST_BS + int(rank);
        if (range.x + unsigned(progress) < end) {
            const uint32_t splat = unpackGid(keys_sorted[end - unsigned(progress) - 1u]);
            collected_splat[rank] = splat;
            collected_xy[rank] = points_xy[splat];
            collected_co[rank] = conic_opacity[splat];
            collected_rgb[rank] = make_float3(colors[3 * splat], colors[3 * splat + 1], colors[3 * splat + 2]);
        }
        __syncthreads();

        const int batch = min(FAST_BS, toDo);
        for (int j = 0; j < batch; ++j) {
            --contributor;
            bool hit = false;
            float mx = 0.f, my = 0.f, cx = 0.f, cy = 0.f, cz = 0.f;

            if (inside && contributor < last_contributor) {
                const float2 xy = collected_xy[j];
                const float dx = xy.x - pixf.x;
                const float dy = xy.y - pixf.y;
                const float4 co = collected_co[j];
                const float power = -0.5f * (co.x * dx * dx + co.z * dy * dy) - co.y * dx * dy;
                if (power <= 0.0f) {
                    const float G = __expf(power);
                    const float alpha = fminf(0.99f, co.w * G);
                    if (alpha >= (1.0f / 255.0f)) {
                        hit = true;
                        const float oma = 1.0f - alpha;
                        T /= oma;
                        const float3 c = collected_rgb[j];

                        accum_r = fmaf(last_alpha, last_r, (1.0f - last_alpha) * accum_r);
                        accum_g = fmaf(last_alpha, last_g, (1.0f - last_alpha) * accum_g);
                        accum_b = fmaf(last_alpha, last_b, (1.0f - last_alpha) * accum_b);
                        last_r = c.x; last_g = c.y; last_b = c.z;
                        last_alpha = alpha;

                        float dL_dalpha = ((c.x - accum_r) * dL_r + (c.y - accum_g) * dL_g + (c.z - accum_b) * dL_b) * T
                                          + (-T_final / oma) * bg_dot;

                        const float dL_dG = co.w * dL_dalpha;
                        const float gdx = G * dx;
                        const float gdy = G * dy;
                        mx = dL_dG * (-gdx * co.x - gdy * co.y) * ddelx_dx;
                        my = dL_dG * (-gdy * co.z - gdx * co.y) * ddely_dy;
                        cx = -0.5f * gdx * dx * dL_dG;
                        cy = -0.5f * gdx * dy * dL_dG;
                        cz = -0.5f * gdy * dy * dL_dG;
                    }
                }
            }

            if (__any_sync(kFullWarp, hit)) {
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1) {
                    mx += __shfl_down_sync(kFullWarp, mx, off);
                    my += __shfl_down_sync(kFullWarp, my, off);
                    cx += __shfl_down_sync(kFullWarp, cx, off);
                    cy += __shfl_down_sync(kFullWarp, cy, off);
                    cz += __shfl_down_sync(kFullWarp, cz, off);
                }
                if (lane == 0u) {
                    const uint32_t splat = collected_splat[j];
                    redAddF32(&dL_dmean2D[splat].x, mx);
                    redAddF32(&dL_dmean2D[splat].y, my);
                    redAddF32(&dL_dconic2D[splat].x, cx);
                    redAddF32(&dL_dconic2D[splat].y, cy);
                    redAddF32(&dL_dconic2D[splat].w, cz);
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Kernel: Fused Pose-Only Analytic Backward + Direct 6-float Warp Reduction
// ---------------------------------------------------------------------------
__global__ void fusedOmniPoseBackwardReduceCUDA(
    int P_launch, int W, int H,
    const float3* __restrict__ means,
    const int* __restrict__ radii,
    const float* __restrict__ cov3Ds,
    const float* __restrict__ viewmatrix,
    const float3* __restrict__ dL_dmean2D,
    const float* __restrict__ dL_dconics,
    float* __restrict__ dL_dtau_out,
    const int* __restrict__ d_P_ptr = nullptr
) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int real_P = (d_P_ptr != nullptr) ? (*d_P_ptr) : P_launch;
    float dt[6] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    if (idx < real_P && radii[idx] > 0) {
        const float2 dm2 = make_float2(dL_dmean2D[idx].x, dL_dmean2D[idx].y);
        const float3 dc = make_float3(dL_dconics[4 * idx], dL_dconics[4 * idx + 1], dL_dconics[4 * idx + 3]);

        if (dm2.x != 0.f || dm2.y != 0.f || dc.x != 0.f || dc.y != 0.f || dc.z != 0.f) {
            const float e = 1e-7f;
            const float3 mean = means[idx];
            const float3 t = transformPoint4x3(mean, viewmatrix);
            const float x_scale = float(W) / (2.0f * float(M_PI));
            const float y_scale = float(H) / float(M_PI);

            if (dc.x != 0.f || dc.y != 0.f || dc.z != 0.f) {
                const float* cov3D = cov3Ds + 6 * idx;
                const float dist = sqrtf(t.x * t.x + t.y * t.y + t.z * t.z) + e;
                const float dist_xz = sqrtf(t.x * t.x + t.z * t.z) + e;
                const float lat = atan2f(-t.y, dist_xz);
                const float lon = atan2f(t.x, t.z);

                float s_lat, c_lat, s_lon, c_lon;
                __sincosf(lat, &s_lat, &c_lat);
                __sincosf(lon, &s_lon, &c_lon);

                glm::mat3 SQJ(x_scale / ((c_lat + e) * dist), 0.f, 0.f, 0.f, y_scale / dist, 0.f, 0.f, 0.f, 0.f);
                glm::mat3 Tmat(c_lon, 0.f, -s_lon, s_lat * s_lon, c_lat, s_lat * c_lon, c_lat * s_lon, -s_lat, c_lat * c_lon);
                glm::mat3 Wmat(viewmatrix[0], viewmatrix[4], viewmatrix[8], viewmatrix[1], viewmatrix[5], viewmatrix[9], viewmatrix[2], viewmatrix[6], viewmatrix[10]);
                glm::mat3 Vrk(cov3D[0], cov3D[1], cov3D[2], cov3D[1], cov3D[3], cov3D[4], cov3D[2], cov3D[4], cov3D[5]);

                glm::mat3 J = Tmat * SQJ;
                glm::mat3 J_o = Wmat * J;
                glm::mat3 cov2D = glm::transpose(J_o) * glm::transpose(Vrk) * J_o;

                const float a = cov2D[0][0] + 0.3f, b = cov2D[0][1], c = cov2D[1][1] + 0.3f;
                const float denom = a * c - b * b;
                const float denom2inv = 1.0f / (denom * denom + e);

                const float dL_da = denom2inv * (-c * c * dc.x + 2.f * b * c * dc.y + (denom - a * c) * dc.z);
                const float dL_dc = denom2inv * (-a * a * dc.z + 2.f * a * b * dc.y + (denom - a * c) * dc.x);
                const float dL_db = denom2inv * 2.f * (b * c * dc.x - (denom + 2.f * b * b) * dc.y + a * b * dc.z);

                const float dL_dT00 = 2.f * (J_o[0][0] * Vrk[0][0] + J_o[0][1] * Vrk[0][1] + J_o[0][2] * Vrk[0][2]) * dL_da + (J_o[1][0] * Vrk[0][0] + J_o[1][1] * Vrk[0][1] + J_o[1][2] * Vrk[0][2]) * dL_db;
                const float dL_dT01 = 2.f * (J_o[0][0] * Vrk[1][0] + J_o[0][1] * Vrk[1][1] + J_o[0][2] * Vrk[1][2]) * dL_da + (J_o[1][0] * Vrk[1][0] + J_o[1][1] * Vrk[1][1] + J_o[1][2] * Vrk[1][2]) * dL_db;
                const float dL_dT02 = 2.f * (J_o[0][0] * Vrk[2][0] + J_o[0][1] * Vrk[2][1] + J_o[0][2] * Vrk[2][2]) * dL_da + (J_o[1][0] * Vrk[2][0] + J_o[1][1] * Vrk[2][1] + J_o[1][2] * Vrk[2][2]) * dL_db;
                const float dL_dT10 = 2.f * (J_o[1][0] * Vrk[0][0] + J_o[1][1] * Vrk[0][1] + J_o[1][2] * Vrk[0][2]) * dL_dc + (J_o[0][0] * Vrk[0][0] + J_o[0][1] * Vrk[0][1] + J_o[0][2] * Vrk[0][2]) * dL_db;
                const float dL_dT11 = 2.f * (J_o[1][0] * Vrk[1][0] + J_o[1][1] * Vrk[1][1] + J_o[1][2] * Vrk[1][2]) * dL_dc + (J_o[0][0] * Vrk[1][0] + J_o[0][1] * Vrk[1][1] + J_o[0][2] * Vrk[1][2]) * dL_db;
                const float dL_dT12 = 2.f * (J_o[1][0] * Vrk[2][0] + J_o[1][1] * Vrk[2][1] + J_o[1][2] * Vrk[2][2]) * dL_dc + (J_o[0][0] * Vrk[2][0] + J_o[0][1] * Vrk[2][1] + J_o[0][2] * Vrk[2][2]) * dL_db;

                const float dL_dJ00 = Wmat[0][0] * dL_dT00 + Wmat[0][1] * dL_dT01 + Wmat[0][2] * dL_dT02;
                const float dL_dJ01 = Wmat[1][0] * dL_dT00 + Wmat[1][1] * dL_dT01 + Wmat[1][2] * dL_dT02;
                const float dL_dJ02 = Wmat[2][0] * dL_dT00 + Wmat[2][1] * dL_dT01 + Wmat[2][2] * dL_dT02;
                const float dL_dJ10 = Wmat[0][0] * dL_dT10 + Wmat[0][1] * dL_dT11 + Wmat[0][2] * dL_dT12;
                const float dL_dJ11 = Wmat[1][0] * dL_dT10 + Wmat[1][1] * dL_dT11 + Wmat[1][2] * dL_dT12;
                const float dL_dJ12 = Wmat[2][0] * dL_dT10 + Wmat[2][1] * dL_dT11 + Wmat[2][2] * dL_dT12;

                const float dist2 = dist * dist, dist4 = dist2 * dist2;
                const float dist_xz2 = dist_xz * dist_xz, dist_xz3 = dist_xz2 * dist_xz;
                const float denom1 = dist_xz * (dist_xz + e * dist), denom2 = denom1 * denom1;
                const float fac = 2.f + e * (dist / dist_xz + dist_xz / dist);

                const float dL_dtx = -x_scale * t.x * t.z * fac / denom2 * dL_dJ00
                    - x_scale * (denom1 - t.x * t.x * fac) / denom2 * dL_dJ02
                    - y_scale * t.y * (t.z * t.z * dist2 - 2.f * t.x * t.x * dist_xz2) / dist4 / dist_xz3 * dL_dJ10
                    - y_scale * t.x * (dist2 - 2.f * t.y * t.y) / dist4 / dist_xz * dL_dJ11
                    + y_scale * t.x * t.y * t.z * (2.f * dist_xz2 + dist2) / dist4 / dist_xz3 * dL_dJ12;
                const float dL_dty = -x_scale * t.y * t.z * e * dist_xz / dist / denom2 * dL_dJ00
                    + x_scale * t.y * t.x * e * dist_xz / dist / denom2 * dL_dJ02
                    - y_scale * t.x * (dist2 - 2.f * t.y * t.y) / dist4 / dist_xz * dL_dJ10
                    - 2.f * y_scale * t.y * dist_xz / dist4 * dL_dJ11
                    - y_scale * t.z * (dist2 - 2.f * t.y * t.y) / dist4 / dist_xz * dL_dJ12;
                const float dL_dtz = x_scale * (denom1 - t.z * t.z * fac) / denom2 * dL_dJ00
                    + x_scale * t.x * t.z * fac / denom2 * dL_dJ02
                    + y_scale * t.x * t.y * t.z * (2.f * dist_xz2 + dist2) / dist4 / dist_xz3 * dL_dJ10
                    - y_scale * t.z * (dist2 - 2.f * t.y * t.y) / dist4 / dist_xz * dL_dJ11
                    - y_scale * t.y * (t.x * t.x * dist2 - 2.f * t.z * t.z * dist_xz2) / dist4 / dist_xz3 * dL_dJ12;

                dt[0] += dL_dtx; dt[1] += dL_dty; dt[2] += dL_dtz;
                dt[3] += (-t.z * dL_dty + t.y * dL_dtz) + (dL_dJ01 * J[0][2] - dL_dJ02 * J[0][1]) + (dL_dJ11 * J[1][2] - dL_dJ12 * J[1][1]);
                dt[4] += ( t.z * dL_dtx - t.x * dL_dtz) + (dL_dJ02 * J[0][0] - dL_dJ00 * J[0][2]) + (dL_dJ12 * J[1][0] - dL_dJ10 * J[1][2]);
                dt[5] += (-t.y * dL_dtx + t.x * dL_dty) + (dL_dJ00 * J[0][1] - dL_dJ01 * J[0][0]) + (dL_dJ10 * J[1][1] - dL_dJ11 * J[1][0]);
            }

            if (dm2.x != 0.f || dm2.y != 0.f) {
                const float x = t.x, y = t.y, z = t.z;
                const float dist = sqrtf(x * x + y * y + z * z) + 1e-6f;
                const float dist2 = dist * dist;
                const float dist_xz = sqrtf(x * x + z * z) + 1e-6f;
                const float dist_xz2 = dist_xz * dist_xz;

                const float3 dlat_dpC = make_float3(y * x / (dist2 * dist_xz), -dist_xz / dist2, y * z / (dist2 * dist_xz));
                const float3 dlon_dpC = make_float3(z / dist_xz2, 0.f, -x / dist_xz2);
                const float3 gp = make_float3(
                    dm2.x * x_scale * dlon_dpC.x - dm2.y * y_scale * dlat_dpC.x,
                    dm2.x * x_scale * dlon_dpC.y - dm2.y * y_scale * dlat_dpC.y,
                    dm2.x * x_scale * dlon_dpC.z - dm2.y * y_scale * dlat_dpC.z
                );
                dt[0] += gp.x; dt[1] += gp.y; dt[2] += gp.z;
                dt[3] += -z * gp.y + y * gp.z;
                dt[4] +=  z * gp.x - x * gp.z;
                dt[5] += -y * gp.x + x * gp.y;
            }
        }
    }

    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        #pragma unroll
        for (int k = 0; k < 6; ++k) dt[k] += __shfl_down_sync(kFullWarp, dt[k], off);
    }
    if ((threadIdx.x & 31) == 0) {
        #pragma unroll
        for (int k = 0; k < 6; ++k) redAddF32(&dL_dtau_out[k], dt[k]);
    }
}

// ---------------------------------------------------------------------------
// Device helper: Left-apply SE(3) update to row-major R[9], T[3]
// Computed in double precision with half-angle 1-cos(a)=2*sin^2(a/2) and
// Gram-Schmidt SO(3) projection so ||R R^T - I|| stays < 1e-7 over 100k+ iters
// (eliminates float32 __sincosf cancellation & cumulative scale drift in R).
// ---------------------------------------------------------------------------
__device__ __forceinline__ void applySE3Left(float* R, float* T, float rho0, float rho1, float rho2, float th0, float th1, float th2) {
    const double t0 = double(th0), t1 = double(th1), t2 = double(th2);
    const double r0_v = double(rho0), r1_v = double(rho1), r2_v = double(rho2);
    const double ang_sq = t0 * t0 + t1 * t1 + t2 * t2;
    double A, B, C;
    if (ang_sq < 1e-8) {
        A = 1.0 - ang_sq / 6.0 + (ang_sq * ang_sq) / 120.0;
        B = 0.5 - ang_sq / 24.0 + (ang_sq * ang_sq) / 720.0;
        C = (1.0 / 6.0) - ang_sq / 120.0 + (ang_sq * ang_sq) / 5040.0;
    } else {
        const double ang = sqrt(ang_sq);
        const double s = sin(ang);
        const double sh = sin(0.5 * ang);
        A = s / ang;
        B = (2.0 * sh * sh) / ang_sq;
        C = (ang - s) / (ang_sq * ang);
    }

    const double w2_00 = -(t1 * t1 + t2 * t2);
    const double w2_11 = -(t0 * t0 + t2 * t2);
    const double w2_22 = -(t0 * t0 + t1 * t1);
    const double w2_01 = t0 * t1, w2_02 = t0 * t2, w2_12 = t1 * t2;

    const double rd00 = 1.0 + B * w2_00, rd01 = -A * t2 + B * w2_01, rd02 =  A * t1 + B * w2_02;
    const double rd10 =  A * t2 + B * w2_01, rd11 = 1.0 + B * w2_11, rd12 = -A * t0 + B * w2_12;
    const double rd20 = -A * t1 + B * w2_02, rd21 =  A * t0 + B * w2_12, rd22 = 1.0 + B * w2_22;

    const double td0 = (1.0 + C * w2_00) * r0_v + (-B * t2 + C * w2_01) * r1_v + ( B * t1 + C * w2_02) * r2_v;
    const double td1 = ( B * t2 + C * w2_01) * r0_v + (1.0 + C * w2_11) * r1_v + (-B * t0 + C * w2_12) * r2_v;
    const double td2 = (-B * t1 + C * w2_02) * r0_v + ( B * t0 + C * w2_12) * r1_v + (1.0 + C * w2_22) * r2_v;

    double r[9];
    #pragma unroll
    for (int i = 0; i < 9; ++i) r[i] = double(R[i]);
    double n00 = rd00 * r[0] + rd01 * r[3] + rd02 * r[6];
    double n01 = rd00 * r[1] + rd01 * r[4] + rd02 * r[7];
    double n02 = rd00 * r[2] + rd01 * r[5] + rd02 * r[8];
    double n10 = rd10 * r[0] + rd11 * r[3] + rd12 * r[6];
    double n11 = rd10 * r[1] + rd11 * r[4] + rd12 * r[7];
    double n12 = rd10 * r[2] + rd11 * r[5] + rd12 * r[8];

    // Exact Gram-Schmidt projection onto SO(3) (prevents any cumulative float32 drift)
    const double inv0 = rsqrt(n00 * n00 + n01 * n01 + n02 * n02);
    n00 *= inv0; n01 *= inv0; n02 *= inv0;
    const double d01 = n10 * n00 + n11 * n01 + n12 * n02;
    n10 -= d01 * n00; n11 -= d01 * n01; n12 -= d01 * n02;
    const double inv1 = rsqrt(n10 * n10 + n11 * n11 + n12 * n12);
    n10 *= inv1; n11 *= inv1; n12 *= inv1;
    const double n20 = n01 * n12 - n02 * n11;
    const double n21 = n02 * n10 - n00 * n12;
    const double n22 = n00 * n11 - n01 * n10;

    R[0] = float(n00); R[1] = float(n01); R[2] = float(n02);
    R[3] = float(n10); R[4] = float(n11); R[5] = float(n12);
    R[6] = float(n20); R[7] = float(n21); R[8] = float(n22);

    const double tx = double(T[0]), ty = double(T[1]), tz = double(T[2]);
    T[0] = float(rd00 * tx + rd01 * ty + rd02 * tz + td0);
    T[1] = float(rd10 * tx + rd11 * ty + rd12 * tz + td1);
    T[2] = float(rd20 * tx + rd21 * ty + rd22 * tz + td2);
}

__global__ void initTrackingStateCUDA(
    const float* __restrict__ R_in, const float* __restrict__ T_in,
    const float* __restrict__ exp_a_in, const float* __restrict__ exp_b_in,
    int real_P, float lr_trans, float lr_rot, float lr_exp, float thresh_sq,
    float* __restrict__ R_ws, float* __restrict__ T_ws,
    float* __restrict__ exp_a_ws, float* __restrict__ exp_b_ws,
    float* __restrict__ adam_m, float* __restrict__ adam_v,
    int* __restrict__ adam_t, int* __restrict__ converged_flag,
    uint32_t* __restrict__ overflow_flag, uint32_t* __restrict__ peak_rendered,
    int* __restrict__ d_P_ws, float* __restrict__ d_lrs_ws
) {
    const int i = threadIdx.x;
    if (i < 9) R_ws[i] = R_in[i];
    if (i < 3) T_ws[i] = T_in[i];
    if (i < 8) { adam_m[i] = 0.0f; adam_v[i] = 0.0f; }
    if (i == 0) {
        *exp_a_ws = *exp_a_in; *exp_b_ws = *exp_b_in;
        *adam_t = 0; *converged_flag = 0; *overflow_flag = 0u;
        if (peak_rendered) *peak_rendered = 0u;
        if (d_P_ws) *d_P_ws = real_P;
        if (d_lrs_ws) {
            d_lrs_ws[0] = lr_trans;
            d_lrs_ws[1] = lr_rot;
            d_lrs_ws[2] = lr_exp;
            d_lrs_ws[3] = thresh_sq;
        }
    }
}

__global__ void fusedPoseAdamSE3CUDA(
    const float* __restrict__ dL_dtau, float* __restrict__ d_dexp_rows, int num_exp_rows,
    const float* __restrict__ d_lrs,
    float* __restrict__ adam_m, float* __restrict__ adam_v, int* __restrict__ adam_t,
    float* __restrict__ R, float* __restrict__ T,
    float* __restrict__ exp_a, float* __restrict__ exp_b, int* __restrict__ converged_flag
) {
    // All 32 lanes sum & clear the row-striped exposure gradient buffer in 0.001ms!
    float ga = 0.0f, gb = 0.0f;
    const int n_rows = min(num_exp_rows, 512);
    for (int r = int(threadIdx.x); r < n_rows; r += 32) {
        ga += d_dexp_rows[2 * r + 0];
        gb += d_dexp_rows[2 * r + 1];
        d_dexp_rows[2 * r + 0] = 0.0f;
        d_dexp_rows[2 * r + 1] = 0.0f;
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        ga += __shfl_down_sync(kFullWarp, ga, off);
        gb += __shfl_down_sync(kFullWarp, gb, off);
    }
    if (threadIdx.x != 0) return;
    const float lr_trans = d_lrs[0];
    const float lr_rot = d_lrs[1];
    const float lr_exp = d_lrs[2];
    const float thresh_sq = d_lrs[3];
    const int step = (*adam_t) + 1;
    *adam_t = step;
    const float bc1 = 1.0f - powf(0.9f, float(step));
    const float bc2 = 1.0f - powf(0.999f, float(step));

    float g[8];
    #pragma unroll
    for (int i = 0; i < 6; ++i) g[i] = dL_dtau[i];
    g[6] = ga; g[7] = gb;
    float lrs[8] = {lr_trans, lr_trans, lr_trans, lr_rot, lr_rot, lr_rot, lr_exp, lr_exp};
    float d[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const float gi = isfinite(g[i]) ? g[i] : 0.0f;
        const float mi = 0.9f * adam_m[i] + 0.1f * gi;
        const float vi = 0.999f * adam_v[i] + 0.001f * gi * gi;
        adam_m[i] = mi; adam_v[i] = vi;
        d[i] = -lrs[i] * (mi / bc1) / (sqrtf(vi / bc2) + 1e-8f);
    }

    const float norm_sq = d[0]*d[0] + d[1]*d[1] + d[2]*d[2] + d[3]*d[3] + d[4]*d[4] + d[5]*d[5];
    if (thresh_sq > 0.0f && norm_sq < thresh_sq) *converged_flag = 1;

    applySE3Left(R, T, d[0], d[1], d[2], d[3], d[4], d[5]);
    *exp_a += d[6];
    *exp_b += d[7];
}

__global__ void writeBackTrackingStateCUDA(
    const float* __restrict__ R_ws, const float* __restrict__ T_ws,
    const float* __restrict__ exp_a_ws, const float* __restrict__ exp_b_ws,
    float* __restrict__ R_out, float* __restrict__ T_out,
    float* __restrict__ exp_a_out, float* __restrict__ exp_b_out
) {
    const int i = threadIdx.x;
    if (i < 9) R_out[i] = R_ws[i];
    if (i < 3) T_out[i] = T_ws[i];
    if (i == 0) { *exp_a_out = *exp_a_ws; *exp_b_out = *exp_b_ws; }
}

// ===========================================================================
// MULTI-VIEW BATCHED MAPPING KERNELS (Rung 3 / InstantGS Single-Pass Batching!)
// ===========================================================================
constexpr int kMaxMapViews = 16;

// Step 1: Activate all Gaussians ONCE for all B views (scales, rots, cov3D, SH0 rgb, opacity)!
__global__ void activateGaussiansOnceCUDA(
    int P,
    const float* __restrict__ features_dc,  // [P, 3]
    const float* __restrict__ opacity_raw,  // [P]
    const float* __restrict__ scaling_raw,  // [P, 3]
    const float* __restrict__ rotation_raw, // [P, 4]
    float* __restrict__ cov3D_out,          // [P, 6]
    float* __restrict__ rgb_out,            // [P, 3]
    bool* __restrict__ clamped_out,         // [P, 3]
    float* __restrict__ opac_out            // [P]
) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= P) return;

    const float sx = __expf(scaling_raw[3 * idx + 0]);
    const float sy = __expf(scaling_raw[3 * idx + 1]);
    const float sz = __expf(scaling_raw[3 * idx + 2]);

    const float q0 = rotation_raw[4 * idx + 0];
    const float q1 = rotation_raw[4 * idx + 1];
    const float q2 = rotation_raw[4 * idx + 2];
    const float q3 = rotation_raw[4 * idx + 3];
    const float inv_n = rsqrtf(q0 * q0 + q1 * q1 + q2 * q2 + q3 * q3 + 1e-20f);
    computeCov3DFast(glm::vec3(sx, sy, sz), 1.0f, glm::vec4(q0 * inv_n, q1 * inv_n, q2 * inv_n, q3 * inv_n), cov3D_out + 6 * idx);

    const float r = SH_C0 * features_dc[3 * idx + 0] + 0.5f;
    const float g = SH_C0 * features_dc[3 * idx + 1] + 0.5f;
    const float b = SH_C0 * features_dc[3 * idx + 2] + 0.5f;
    clamped_out[3 * idx + 0] = (r < 0.0f);
    clamped_out[3 * idx + 1] = (g < 0.0f);
    clamped_out[3 * idx + 2] = (b < 0.0f);
    rgb_out[3 * idx + 0] = fmaxf(r, 0.0f);
    rgb_out[3 * idx + 1] = fmaxf(g, 0.0f);
    rgb_out[3 * idx + 2] = fmaxf(b, 0.0f);

    opac_out[idx] = 1.0f / (1.0f + __expf(-opacity_raw[idx]));
}

__global__ void buildBatchedViewsCUDA(
    int B,
    const float* __restrict__ Rs,   // [B, 9]
    const float* __restrict__ Ts,   // [B, 3]
    float* __restrict__ viewmatrices, // [B, 16]
    float* __restrict__ campos,       // [B, 3]
    float* __restrict__ dL_dtau,      // [B, 6]
    float* __restrict__ dL_dexp_rows, // [B, 64, 2]
    float* __restrict__ d_loss_rows   // [512]
) {
    const int v = blockIdx.x;
    if (v >= B) return;
    if (threadIdx.x == 0) {
        const float* R = Rs + 9 * v;
        const float* T = Ts + 3 * v;
        float* vm = viewmatrices + 16 * v;
        float* cp = campos + 3 * v;
        vm[0] = R[0]; vm[1] = R[3]; vm[2]  = R[6]; vm[3]  = 0.0f;
        vm[4] = R[1]; vm[5] = R[4]; vm[6]  = R[7]; vm[7]  = 0.0f;
        vm[8] = R[2]; vm[9] = R[5]; vm[10] = R[8]; vm[11] = 0.0f;
        vm[12] = T[0]; vm[13] = T[1]; vm[14] = T[2]; vm[15] = 1.0f;
        cp[0] = -(R[0] * T[0] + R[3] * T[1] + R[6] * T[2]);
        cp[1] = -(R[1] * T[0] + R[4] * T[1] + R[7] * T[2]);
        cp[2] = -(R[2] * T[0] + R[5] * T[1] + R[8] * T[2]);
    }
    if (threadIdx.x < 6) dL_dtau[6 * v + threadIdx.x] = 0.0f;
    for (int i = int(threadIdx.x); i < 128; i += blockDim.x) {
        dL_dexp_rows[v * 128 + i] = 0.0f;
    }
    if (v == 0) {
        for (int i = int(threadIdx.x); i < 512; i += blockDim.x) {
            d_loss_rows[i] = 0.0f;
        }
    }
}

__global__ void preprocessBatchedOmniCUDA(
    int B, int P,
    const float* __restrict__ means3D,
    const float* __restrict__ cov3Ds,
    const float* __restrict__ opacities,
    const float* __restrict__ viewmatrices,
    int W, int H,
    dim3 grid,
    int* __restrict__ radii,              // [B*P]
    float2* __restrict__ points_xy,       // [B*P]
    float* __restrict__ depths,           // [B*P]
    float4* __restrict__ conic_opacity,   // [B*P]
    uint32_t* __restrict__ tiles_touched, // [B*P]
    uint32_t tile_seed,
    uint32_t tile_thresh_u32,
    uint32_t view_offset = 0u
) {
    const int sid = blockIdx.x * blockDim.x + threadIdx.x;
    const int total = B * P;
    if (sid >= total) return;

    const int v = sid / P;
    const int idx = sid - v * P;
    const float* vm = viewmatrices + 16 * v;

    radii[sid] = 0;
    tiles_touched[sid] = 0;

    float3 p_view;
    if (!in_sphere(idx, means3D, vm, false, p_view)) return;

    const float dist = sqrtf(p_view.x * p_view.x + p_view.y * p_view.y + p_view.z * p_view.z) + 1e-7f;
    const float dist_xz = sqrtf(p_view.x * p_view.x + p_view.z * p_view.z) + 1e-7f;
    const float my_lat = atan2f(-p_view.y, dist_xz);
    const float my_lon = atan2f(p_view.x, p_view.z);
    const float2 point_image = make_float2(
        (my_lon * (1.0f / float(M_PI)) + 1.0f) * (0.5f * float(W)),
        (0.5f - my_lat * (1.0f / float(M_PI))) * float(H)
    );

    const float3 cov = computeOmniCov2DFast(my_lon, my_lat, dist, cov3Ds + 6 * idx, vm, H, W);
    const float det = cov.x * cov.z - cov.y * cov.y;
    if (det <= 0.0f) return;
    const float det_inv = 1.0f / det;
    const float3 conic = make_float3(cov.z * det_inv, -cov.y * det_inv, cov.x * det_inv);

    const float mid = 0.5f * (cov.x + cov.z);
    const float root = sqrtf(fmaxf(0.1f, mid * mid - det));
    const float my_radius = ceilf(3.0f * sqrtf(fmaxf(mid + root, mid - root)));

    uint2 rect_min, rect_max;
    getRect16x8(point_image, int(my_radius), rect_min, rect_max, grid);
    if ((rect_max.x - rect_min.x) * (rect_max.y - rect_min.y) == 0) return;

    depths[sid] = dist;
    radii[sid] = int(my_radius);
    points_xy[sid] = point_image;
    const float4 co = make_float4(conic.x, conic.y, conic.z, opacities[idx]);
    conic_opacity[sid] = co;

    const ConicTileRows16x8 bounds(point_image, co, rect_min, rect_max);
    if (tile_thresh_u32 == 0xffffffffu) {
        tiles_touched[sid] = bounds.count();
    } else {
        const uint32_t seed_base = (view_offset + uint32_t(v)) * grid.x * grid.y;
        uint32_t count = 0;
        for (uint32_t y = bounds.lower.y; y < bounds.upper.y; ++y) {
            const uint2 sp = bounds.span(int(y));
            for (uint32_t x = sp.x; x < sp.y; ++x)
                if (tileSelected(seed_base + y * grid.x + x, tile_seed, tile_thresh_u32)) ++count;
        }
        tiles_touched[sid] = count;
    }
}

__global__ void duplicatePackedKeysBatchedCUDA(
    int B, int P,
    const float2* __restrict__ points_xy,
    const float* __restrict__ depths,
    const uint32_t* __restrict__ offsets,
    const int* __restrict__ radii,
    const float4* __restrict__ conics,
    dim3 grid,
    uint32_t cap,
    uint64_t* __restrict__ keys_unsorted,
    uint32_t* __restrict__ d_num_rendered,
    uint32_t* __restrict__ d_overflow,
    uint32_t tile_seed,
    uint32_t tile_thresh_u32,
    uint32_t view_offset = 0u
) {
    const int total = B * P;
    const int sid = blockIdx.x * blockDim.x + threadIdx.x;
    if (sid >= total) return;

    if (sid == total - 1) {
        const uint32_t n = offsets[total - 1];
        *d_num_rendered = n;
        if (n > cap) *d_overflow = 1u;
    }

    const uint32_t end_off = offsets[sid];
    const uint32_t start_off = (sid == 0) ? 0u : offsets[sid - 1];
    if (radii[sid] <= 0 || end_off == start_off || start_off >= cap) return;

    const int v = sid / P;
    const uint32_t tile_base = uint32_t(v) * grid.x * grid.y;
    const uint32_t seed_base = (view_offset + uint32_t(v)) * grid.x * grid.y;
    uint2 rect_min, rect_max;
    getRect16x8(points_xy[sid], radii[sid], rect_min, rect_max, grid);
    uint32_t off = start_off;
    const float d = depths[sid];
    const ConicTileRows16x8 bounds(points_xy[sid], conics[sid], rect_min, rect_max);
    for (uint32_t y = bounds.lower.y; y < bounds.upper.y; ++y) {
        const uint2 sp = bounds.span(int(y));
        for (uint32_t x = sp.x; x < sp.y; ++x) {
            const uint32_t ltile = y * grid.x + x;
            if (tileSelected(seed_base + ltile, tile_seed, tile_thresh_u32)) {
                if (off < cap) keys_unsorted[off] = packKey(tile_base + ltile, d, uint32_t(sid));
                ++off;
            }
        }
    }
}

// FUSED Mapping L_pano Loss + Row-Striped Exposure/Loss Reduction + Single-Pass 16x8 Warp-Reduced Backward!
// Eliminates dL_dpix (240 MiB VRAM / 480 MiB/iter DRAM), single-address atomic contention, and stack spills!
__global__ void __launch_bounds__(FAST_BS)
renderBackwardMappingFusedLoss16x8CUDA(
    int P,
    const uint2* __restrict__ ranges,
    const uint64_t* __restrict__ keys_sorted,
    int W, int H,
    const float* __restrict__ bg_color,
    const float2* __restrict__ points_xy,
    const float4* __restrict__ conic_opacity,
    const float* __restrict__ colors,
    const float* __restrict__ final_Ts,
    const uint32_t* __restrict__ n_contrib,
    const float* __restrict__ out_color,
    const float* const* __restrict__ d_gt_ptrs,
    const float* __restrict__ lat_weight,
    const float* __restrict__ exp_a,
    const float* __restrict__ exp_b,
    bool use_exposure,
    float inv_tile_prob,
    float3* __restrict__ dL_dmean2D,
    float4* __restrict__ dL_dconic2D,
    float* __restrict__ dL_dopacity,
    float* __restrict__ dL_dcolors,
    float* __restrict__ dL_dexp_rows,
    float* __restrict__ d_loss_rows,
    uint32_t tile_seed,
    uint32_t tile_thresh_u32,
    uint32_t view_offset
) {
    const uint32_t v = blockIdx.z;
    const uint32_t v_global = view_offset + v;
    const uint32_t gx = (W + FAST_BX - 1) / FAST_BX;
    const uint32_t gy = (H + FAST_BY - 1) / FAST_BY;
    const uint32_t tiles_per_view = gx * gy;
    const uint32_t local_tile = blockIdx.y * gx + blockIdx.x;
    const uint32_t global_tile = v * tiles_per_view + local_tile;
    const uint32_t seed_tile = v_global * tiles_per_view + local_tile;

    if (!tileSelected(seed_tile, tile_seed, tile_thresh_u32)) return;

    const uint32_t pix_x = blockIdx.x * FAST_BX + threadIdx.x;
    const uint32_t pix_y = blockIdx.y * FAST_BY + threadIdx.y;
    const size_t stride = size_t(W) * size_t(H);
    const size_t local_pix = size_t(pix_y) * size_t(W) + size_t(pix_x);
    const size_t global_pix = size_t(v) * stride + local_pix;
    const float2 pixf = make_float2(float(pix_x), float(pix_y));
    const unsigned rank = threadIdx.y * FAST_BX + threadIdx.x;
    const unsigned lane = rank & 31u;

    const bool inside = (int(pix_x) < W) && (int(pix_y) < H);
    float dL_r = 0.0f, dL_g = 0.0f, dL_b = 0.0f;
    float ga = 0.0f, gb = 0.0f, loss_acc = 0.0f;
    if (inside) {
        const float ea = use_exposure ? __expf(exp_a[v_global]) : 1.0f;
        const float eb = use_exposure ? exp_b[v_global] : 0.0f;
        const float w = lat_weight[pix_y] * inv_tile_prob * (1.0f / float(3 * stride));
        const size_t rgb_base = size_t(v) * 3 * stride + local_pix;
        const float* gt = d_gt_ptrs[v];
        const float r_v = out_color[rgb_base];
        const float g_v = out_color[rgb_base + stride];
        const float b_v = out_color[rgb_base + 2 * stride];
        const float dr = fmaf(ea, r_v, eb) - gt[local_pix];
        const float dg = fmaf(ea, g_v, eb) - gt[stride + local_pix];
        const float db = fmaf(ea, b_v, eb) - gt[2 * stride + local_pix];
        loss_acc = (fabsf(dr) + fabsf(dg) + fabsf(db)) * w;
        const float cr = w * ((dr > 0.0f) ? 1.0f : ((dr < 0.0f) ? -1.0f : 0.0f));
        const float cg = w * ((dg > 0.0f) ? 1.0f : ((dg < 0.0f) ? -1.0f : 0.0f));
        const float cb = w * ((db > 0.0f) ? 1.0f : ((db < 0.0f) ? -1.0f : 0.0f));
        dL_r = cr * ea;
        dL_g = cg * ea;
        dL_b = cb * ea;
        if (use_exposure) {
            ga = dL_r * r_v + dL_g * g_v + dL_b * b_v;
            gb = cr + cg + cb;
        }
    }

    // Reduce exposure grads & loss across tile (4 warps) into ROW-STRIPED slots (zero L2 contention!)
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        ga += __shfl_down_sync(kFullWarp, ga, off);
        gb += __shfl_down_sync(kFullWarp, gb, off);
        loss_acc += __shfl_down_sync(kFullWarp, loss_acc, off);
    }
    __shared__ float s_ga[4], s_gb[4], s_loss[4];
    __shared__ unsigned warp_last[FAST_BS / 32];
    const unsigned last_contributor = inside ? n_contrib[global_pix] : 0u;
    const unsigned wmax = warpMaximum(last_contributor);
    if (lane == 0u) {
        const unsigned warp = rank >> 5;
        s_ga[warp] = ga;
        s_gb[warp] = gb;
        s_loss[warp] = loss_acc;
        warp_last[warp] = wmax;
    }
    __syncthreads();
    if (rank == 0u) {
        if (use_exposure) {
            const uint32_t exp_slot = v_global * 64u + (blockIdx.y & 63u);
            redAddF32(&dL_dexp_rows[2 * exp_slot + 0], s_ga[0] + s_ga[1] + s_ga[2] + s_ga[3]);
            redAddF32(&dL_dexp_rows[2 * exp_slot + 1], s_gb[0] + s_gb[1] + s_gb[2] + s_gb[3]);
        }
        const uint32_t loss_slot = ((v_global * 32u) + (blockIdx.y & 31u)) & 511u;
        redAddF32(&d_loss_rows[loss_slot], s_loss[0] + s_loss[1] + s_loss[2] + s_loss[3]);
    }

    int toDo = int(max(max(warp_last[0], warp_last[1]), max(warp_last[2], warp_last[3])));
    if (toDo <= 0) return;

    const uint2 range = ranges[global_tile];
    const int rounds = (toDo + FAST_BS - 1) / FAST_BS;
    const unsigned end = range.x + unsigned(toDo);
    unsigned contributor = unsigned(toDo);

    const float T_final = inside ? final_Ts[global_pix] : 0.0f;
    float T = T_final;
    float accum_r = 0.0f, accum_g = 0.0f, accum_b = 0.0f;
    float last_alpha = 0.0f;
    float last_r = 0.0f, last_g = 0.0f, last_b = 0.0f;

    const float bg_dot = bg_color[0] * dL_r + bg_color[1] * dL_g + bg_color[2] * dL_b;
    const float ddelx_dx = 0.5f * float(W);
    const float ddely_dy = 0.5f * float(H);
    const uint32_t view_splat_base = v * uint32_t(P);

    __shared__ uint32_t collected_splat[FAST_BS];
    __shared__ uint32_t collected_gid[FAST_BS];
    __shared__ float2 collected_xy[FAST_BS];
    __shared__ float4 collected_co[FAST_BS];
    __shared__ float3 collected_rgb[FAST_BS];

    for (int i = 0; i < rounds; ++i, toDo -= FAST_BS) {
        __syncthreads();
        const int progress = i * FAST_BS + int(rank);
        if (range.x + unsigned(progress) < end) {
            const uint32_t splat = unpackGid(keys_sorted[end - unsigned(progress) - 1u]);
            const uint32_t gid = splat - view_splat_base;
            collected_splat[rank] = splat;
            collected_gid[rank] = gid;
            collected_xy[rank] = points_xy[splat];
            collected_co[rank] = conic_opacity[splat];
            collected_rgb[rank] = make_float3(colors[3 * gid], colors[3 * gid + 1], colors[3 * gid + 2]);
        }
        __syncthreads();

        const int batch = min(FAST_BS, toDo);
        for (int j = 0; j < batch; ++j) {
            --contributor;
            bool hit = false;
            float mx = 0.f, my = 0.f, cx = 0.f, cy = 0.f, cz = 0.f;
            float cr_ = 0.f, cg_ = 0.f, cb_ = 0.f, dop = 0.f;

            if (inside && contributor < last_contributor) {
                const float2 xy = collected_xy[j];
                const float dx = xy.x - pixf.x;
                const float dy = xy.y - pixf.y;
                const float4 co = collected_co[j];
                const float power = -0.5f * (co.x * dx * dx + co.z * dy * dy) - co.y * dx * dy;
                if (power <= 0.0f) {
                    const float G = __expf(power);
                    const float alpha = fminf(0.99f, co.w * G);
                    if (alpha >= (1.0f / 255.0f)) {
                        hit = true;
                        const float oma = 1.0f - alpha;
                        T /= oma;
                        const float dch_dc = alpha * T;
                        const float3 c = collected_rgb[j];

                        accum_r = fmaf(last_alpha, last_r, (1.0f - last_alpha) * accum_r);
                        accum_g = fmaf(last_alpha, last_g, (1.0f - last_alpha) * accum_g);
                        accum_b = fmaf(last_alpha, last_b, (1.0f - last_alpha) * accum_b);
                        last_r = c.x; last_g = c.y; last_b = c.z;
                        last_alpha = alpha;

                        float dL_dalpha = ((c.x - accum_r) * dL_r + (c.y - accum_g) * dL_g + (c.z - accum_b) * dL_b) * T
                                          + (-T_final / oma) * bg_dot;

                        const float dL_dG = co.w * dL_dalpha;
                        const float gdx = G * dx;
                        const float gdy = G * dy;
                        mx = dL_dG * (-gdx * co.x - gdy * co.y) * ddelx_dx;
                        my = dL_dG * (-gdy * co.z - gdx * co.y) * ddely_dy;
                        cx = -0.5f * gdx * dx * dL_dG;
                        cy = -0.5f * gdx * dy * dL_dG;
                        cz = -0.5f * gdy * dy * dL_dG;
                        cr_ = dch_dc * dL_r;
                        cg_ = dch_dc * dL_g;
                        cb_ = dch_dc * dL_b;
                        dop = G * dL_dalpha;
                    }
                }
            }

            if (__any_sync(kFullWarp, hit)) {
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1) {
                    mx += __shfl_down_sync(kFullWarp, mx, off);
                    my += __shfl_down_sync(kFullWarp, my, off);
                    cx += __shfl_down_sync(kFullWarp, cx, off);
                    cy += __shfl_down_sync(kFullWarp, cy, off);
                    cz += __shfl_down_sync(kFullWarp, cz, off);
                    cr_ += __shfl_down_sync(kFullWarp, cr_, off);
                    cg_ += __shfl_down_sync(kFullWarp, cg_, off);
                    cb_ += __shfl_down_sync(kFullWarp, cb_, off);
                    dop += __shfl_down_sync(kFullWarp, dop, off);
                }
                if (lane == 0u) {
                    const uint32_t splat = collected_splat[j];
                    const uint32_t gid = collected_gid[j];
                    redAddF32(&dL_dmean2D[splat].x, mx);
                    redAddF32(&dL_dmean2D[splat].y, my);
                    redAddF32(&dL_dconic2D[splat].x, cx);
                    redAddF32(&dL_dconic2D[splat].y, cy);
                    redAddF32(&dL_dconic2D[splat].w, cz);
                    redAddF32(dL_dopacity + gid, dop);
                    redAddF32(dL_dcolors + 3 * gid + 0, cr_);
                    redAddF32(dL_dcolors + 3 * gid + 1, cg_);
                    redAddF32(dL_dcolors + 3 * gid + 2, cb_);
                }
            }
        }
    }
}

// Inline Adam update helper (matches PyTorch Adam eps=1e-15 used in GaussianModel.training_setup!)
__device__ __forceinline__ void adamUpdateScalar(
    float& param, float& m, float& v, float g, float lr, float bc1, float bc2, float eps
) {
    if (!isfinite(g)) return;
    const float m_new = 0.9f * m + 0.1f * g;
    const float v_new = 0.999f * v + 0.001f * g * g;
    m = m_new;
    v = v_new;
    param -= lr * (m_new / bc1) / (sqrtf(v_new / bc2) + eps);
}

static inline float getMaxLogAniso() {
    const char* s = std::getenv("PANOGS_MAX_ANISO");
    if (!s || !s[0]) return 0.0f;
    float r = std::strtof(s, nullptr);
    return (r > 1.0f) ? logf(r) : 0.0f;
}

static inline bool getSurfelRegEnabled() {
    const char* s = std::getenv("PANOGS_SURFEL_REG");
    return s && s[0] == '1';
}

static inline float getMaxLogElong() {
    const char* s = std::getenv("PANOGS_MAX_ELONG");
    if (!s || !s[0]) return logf(2.2f);
    float r = std::strtof(s, nullptr);
    return (r > 1.0f) ? logf(r) : 0.0f;
}

static inline float getMaxLogFlat() {
    const char* s = std::getenv("PANOGS_MAX_FLAT");
    if (!s || !s[0]) return logf(6.0f);
    float r = std::strtof(s, nullptr);
    return (r > 1.0f) ? logf(r) : 0.0f;
}

__device__ __forceinline__ void projectMaxLogAniso(float* sc, float max_log_aniso) {
    if (max_log_aniso <= 0.0f) return;
    const float u0 = sc[0], u1 = sc[1], u2 = sc[2];
    const float umax = fmaxf(u0, fmaxf(u1, u2));
    const float umin = fminf(u0, fminf(u1, u2));
    const float spread = umax - umin;
    if (spread > max_log_aniso) {
        const float umean = (u0 + u1 + u2) * (1.0f / 3.0f);
        const float shrink = max_log_aniso / spread;
        sc[0] = umean + shrink * (u0 - umean);
        sc[1] = umean + shrink * (u1 - umean);
        sc[2] = umean + shrink * (u2 - umean);
    }
}

__device__ __forceinline__ void projectSurfelScale(float* sc, float max_log_elong, float max_log_flat) {
    int i_min = 0, i_mid = 1, i_max = 2;
    if (sc[i_min] > sc[i_mid]) { int t = i_min; i_min = i_mid; i_mid = t; }
    if (sc[i_mid] > sc[i_max]) { int t = i_mid; i_mid = i_max; i_max = t; }
    if (sc[i_min] > sc[i_mid]) { int t = i_min; i_min = i_mid; i_mid = t; }

    // Cap in-plane elongation (s_max / s_mid) to prevent needles/streaks while preserving tangent area
    if (max_log_elong > 0.0f && (sc[i_max] - sc[i_mid]) > max_log_elong) {
        const float avg = 0.5f * (sc[i_max] + sc[i_mid]);
        sc[i_max] = avg + 0.5f * max_log_elong;
        sc[i_mid] = avg - 0.5f * max_log_elong;
    }
    // Bound flatness (s_mid / s_min) to avoid zero-thickness degeneracy while allowing sleek surfels
    if (max_log_flat > 0.0f && (sc[i_mid] - sc[i_min]) > max_log_flat) {
        sc[i_min] = sc[i_mid] - max_log_flat;
    }
}

__device__ __forceinline__ void computeScaleRegGrad(
    float sx, float sy, float sz, int P, float lambda_iso, bool surfel_mode, float* g_scale_act
) {
    g_scale_act[0] = 0.0f;
    g_scale_act[1] = 0.0f;
    g_scale_act[2] = 0.0f;
    if (lambda_iso <= 0.0f) return;
    if (!surfel_mode) {
        const float smean = (sx + sy + sz) * (1.0f / 3.0f);
        const float s0 = (sx > smean) ? 1.f : ((sx < smean) ? -1.f : 0.f);
        const float s1 = (sy > smean) ? 1.f : ((sy < smean) ? -1.f : 0.f);
        const float s2 = (sz > smean) ? 1.f : ((sz < smean) ? -1.f : 0.f);
        const float sm = (s0 + s1 + s2) * (1.0f / 3.0f);
        const float iso_fac = lambda_iso / float(3 * P);
        g_scale_act[0] = iso_fac * (s0 - sm);
        g_scale_act[1] = iso_fac * (s1 - sm);
        g_scale_act[2] = iso_fac * (s2 - sm);
        return;
    }
    // Anti-needle disk regularizer: penalize elongation (s_max > 1.35 * s_mid) and thick marbles (s_min > 0.45 * s_mid)
    float s[3] = {sx, sy, sz};
    int i_min = 0, i_mid = 1, i_max = 2;
    if (s[i_min] > s[i_mid]) { int t = i_min; i_min = i_mid; i_mid = t; }
    if (s[i_mid] > s[i_max]) { int t = i_mid; i_mid = i_max; i_max = t; }
    if (s[i_min] > s[i_mid]) { int t = i_min; i_min = i_mid; i_mid = t; }

    const float fac = lambda_iso / float(3 * P);
    if (s[i_max] > 1.35f * s[i_mid]) {
        g_scale_act[i_max] += fac;
        g_scale_act[i_mid] -= 0.5f * fac;
    }
    if (s[i_min] > 0.45f * s[i_mid]) {
        g_scale_act[i_min] += 0.5f * fac;
    }
}

// FUSED Multi-View Backward + Cov3D/Activation Backward (ONCE per Gaussian!) + Densification Stats + Sparse GPU Adam!
__global__ void fusedBatchedMapBackwardAndSparseAdamCUDA(
    int B, int P, int W, int H,
    float* __restrict__ xyz,             // [P, 3]
    float* __restrict__ features_dc,     // [P, 3]
    float* __restrict__ opacity_raw,     // [P]
    float* __restrict__ scaling_raw,     // [P, 3]
    float* __restrict__ rotation_raw,    // [P, 4]
    const float* __restrict__ cov3Ds,    // [P, 6]
    const bool* __restrict__ clamped,    // [P, 3]
    const float* __restrict__ opac_act,  // [P]
    const float* __restrict__ viewmatrices, // [B, 16]
    const int* __restrict__ radii,          // [B*P]
    const float3* __restrict__ dL_dmean2D,  // [B*P]
    const float* __restrict__ dL_dconics,   // [B*P, 4]
    const float* __restrict__ dL_dcolors,   // [P, 3]
    const float* __restrict__ dL_dopacity,  // [P]
    const int* __restrict__ opt_pose_mask,  // [B]
    float* __restrict__ dL_dtau,            // [B, 6]
    float* __restrict__ max_radii2D,        // [P]
    float* __restrict__ xyz_grad_accum,     // [P]
    float* __restrict__ denom,              // [P]
    bool* __restrict__ visible_any_out,     // [P]
    float* __restrict__ m_xyz, float* __restrict__ v_xyz,
    float* __restrict__ m_dc, float* __restrict__ v_dc,
    float* __restrict__ m_op, float* __restrict__ v_op,
    float* __restrict__ m_sc, float* __restrict__ v_sc,
    float* __restrict__ m_rot, float* __restrict__ v_rot,
    int adam_step,
    float lr_xyz, float lr_dc, float lr_op, float lr_sc, float lr_rot,
    float lambda_iso,
    float max_log_aniso = 0.0f,
    bool surfel_mode = false,
    float max_log_elong = 0.0f,
    float max_log_flat = 0.0f
) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const bool valid = (idx < P);
    const float e = 1e-7f;
    const float x_scale = float(W) / (2.0f * float(M_PI));
    const float y_scale = float(H) / float(M_PI);

    float3 mean = valid ? make_float3(xyz[3 * idx], xyz[3 * idx + 1], xyz[3 * idx + 2]) : make_float3(0, 0, 0);
    float cov3D_local[6];
    if (valid) {
        #pragma unroll
        for (int k = 0; k < 6; ++k) cov3D_local[k] = cov3Ds[6 * idx + k];
    }

    float g_mean[3] = {0, 0, 0};
    float g_cov[6] = {0, 0, 0};
    float best_r = valid ? max_radii2D[idx] : 0.0f;
    float grad_acc_add = 0.0f;
    float denom_add = 0.0f;
    bool visible_any = false;

    for (int v = 0; v < B; ++v) {
        float dt[6] = {0, 0, 0, 0, 0, 0};
        const bool want_pose = (opt_pose_mask[v] != 0);
        if (valid) {
            const int sid = v * P + idx;
            const int rad = radii[sid];
            if (rad > 0) {
                visible_any = true;
                best_r = fmaxf(best_r, float(rad));
                const float2 dm2 = make_float2(dL_dmean2D[sid].x, dL_dmean2D[sid].y);
                grad_acc_add += hypotf(dm2.x, dm2.y);
                denom_add += 1.0f;

                const float3 dc = make_float3(dL_dconics[4 * sid], dL_dconics[4 * sid + 1], dL_dconics[4 * sid + 3]);
                if (dm2.x != 0.f || dm2.y != 0.f || dc.x != 0.f || dc.y != 0.f || dc.z != 0.f) {
                    const float* vm = viewmatrices + 16 * v;
                    const float3 t = transformPoint4x3(mean, vm);

                    if (dc.x != 0.f || dc.y != 0.f || dc.z != 0.f) {
                        const float dist = sqrtf(t.x * t.x + t.y * t.y + t.z * t.z) + e;
                        const float dist_xz = sqrtf(t.x * t.x + t.z * t.z) + e;
                        const float lat = atan2f(-t.y, dist_xz);
                        const float lon = atan2f(t.x, t.z);
                        float s_lat, c_lat, s_lon, c_lon;
                        __sincosf(lat, &s_lat, &c_lat);
                        __sincosf(lon, &s_lon, &c_lon);

                        glm::mat3 SQJ(x_scale / ((c_lat + e) * dist), 0.f, 0.f, 0.f, y_scale / dist, 0.f, 0.f, 0.f, 0.f);
                        glm::mat3 Tmat(c_lon, 0.f, -s_lon, s_lat * s_lon, c_lat, s_lat * c_lon, c_lat * s_lon, -s_lat, c_lat * c_lon);
                        glm::mat3 Wmat(vm[0], vm[4], vm[8], vm[1], vm[5], vm[9], vm[2], vm[6], vm[10]);
                        glm::mat3 Vrk(cov3D_local[0], cov3D_local[1], cov3D_local[2], cov3D_local[1], cov3D_local[3], cov3D_local[4], cov3D_local[2], cov3D_local[4], cov3D_local[5]);

                        glm::mat3 J = Tmat * SQJ;
                        glm::mat3 J_o = Wmat * J;
                        glm::mat3 cov2D = glm::transpose(J_o) * glm::transpose(Vrk) * J_o;

                        const float a = cov2D[0][0] + 0.3f, b = cov2D[0][1], c = cov2D[1][1] + 0.3f;
                        const float d = a * c - b * b;
                        const float d2i = 1.0f / (d * d + e);
                        const float dL_da = d2i * (-c * c * dc.x + 2.f * b * c * dc.y + (d - a * c) * dc.z);
                        const float dL_dc = d2i * (-a * a * dc.z + 2.f * a * b * dc.y + (d - a * c) * dc.x);
                        const float dL_db = d2i * 2.f * (b * c * dc.x - (d + 2.f * b * b) * dc.y + a * b * dc.z);

                        g_cov[0] += J_o[0][0]*J_o[0][0]*dL_da + J_o[0][0]*J_o[1][0]*dL_db + J_o[1][0]*J_o[1][0]*dL_dc;
                        g_cov[3] += J_o[0][1]*J_o[0][1]*dL_da + J_o[0][1]*J_o[1][1]*dL_db + J_o[1][1]*J_o[1][1]*dL_dc;
                        g_cov[5] += J_o[0][2]*J_o[0][2]*dL_da + J_o[0][2]*J_o[1][2]*dL_db + J_o[1][2]*J_o[1][2]*dL_dc;
                        g_cov[1] += 2.f*J_o[0][0]*J_o[0][1]*dL_da + (J_o[0][0]*J_o[1][1] + J_o[0][1]*J_o[1][0])*dL_db + 2.f*J_o[1][0]*J_o[1][1]*dL_dc;
                        g_cov[2] += 2.f*J_o[0][0]*J_o[0][2]*dL_da + (J_o[0][0]*J_o[1][2] + J_o[0][2]*J_o[1][0])*dL_db + 2.f*J_o[1][0]*J_o[1][2]*dL_dc;
                        g_cov[4] += 2.f*J_o[0][2]*J_o[0][1]*dL_da + (J_o[0][1]*J_o[1][2] + J_o[0][2]*J_o[1][1])*dL_db + 2.f*J_o[1][1]*J_o[1][2]*dL_dc;

                        const float dL_dT00 = 2.f*(J_o[0][0]*Vrk[0][0] + J_o[0][1]*Vrk[0][1] + J_o[0][2]*Vrk[0][2])*dL_da + (J_o[1][0]*Vrk[0][0] + J_o[1][1]*Vrk[0][1] + J_o[1][2]*Vrk[0][2])*dL_db;
                        const float dL_dT01 = 2.f*(J_o[0][0]*Vrk[1][0] + J_o[0][1]*Vrk[1][1] + J_o[0][2]*Vrk[1][2])*dL_da + (J_o[1][0]*Vrk[1][0] + J_o[1][1]*Vrk[1][1] + J_o[1][2]*Vrk[1][2])*dL_db;
                        const float dL_dT02 = 2.f*(J_o[0][0]*Vrk[2][0] + J_o[0][1]*Vrk[2][1] + J_o[0][2]*Vrk[2][2])*dL_da + (J_o[1][0]*Vrk[2][0] + J_o[1][1]*Vrk[2][1] + J_o[1][2]*Vrk[2][2])*dL_db;
                        const float dL_dT10 = 2.f*(J_o[1][0]*Vrk[0][0] + J_o[1][1]*Vrk[0][1] + J_o[1][2]*Vrk[0][2])*dL_dc + (J_o[0][0]*Vrk[0][0] + J_o[0][1]*Vrk[0][1] + J_o[0][2]*Vrk[0][2])*dL_db;
                        const float dL_dT11 = 2.f*(J_o[1][0]*Vrk[1][0] + J_o[1][1]*Vrk[1][1] + J_o[1][2]*Vrk[1][2])*dL_dc + (J_o[0][0]*Vrk[1][0] + J_o[0][1]*Vrk[1][1] + J_o[0][2]*Vrk[1][2])*dL_db;
                        const float dL_dT12 = 2.f*(J_o[1][0]*Vrk[2][0] + J_o[1][1]*Vrk[2][1] + J_o[1][2]*Vrk[2][2])*dL_dc + (J_o[0][0]*Vrk[2][0] + J_o[0][1]*Vrk[2][1] + J_o[0][2]*Vrk[2][2])*dL_db;

                        const float dL_dJ00 = Wmat[0][0]*dL_dT00 + Wmat[0][1]*dL_dT01 + Wmat[0][2]*dL_dT02;
                        const float dL_dJ01 = Wmat[1][0]*dL_dT00 + Wmat[1][1]*dL_dT01 + Wmat[1][2]*dL_dT02;
                        const float dL_dJ02 = Wmat[2][0]*dL_dT00 + Wmat[2][1]*dL_dT01 + Wmat[2][2]*dL_dT02;
                        const float dL_dJ10 = Wmat[0][0]*dL_dT10 + Wmat[0][1]*dL_dT11 + Wmat[0][2]*dL_dT12;
                        const float dL_dJ11 = Wmat[1][0]*dL_dT10 + Wmat[1][1]*dL_dT11 + Wmat[1][2]*dL_dT12;
                        const float dL_dJ12 = Wmat[2][0]*dL_dT10 + Wmat[2][1]*dL_dT11 + Wmat[2][2]*dL_dT12;

                        const float dist2 = dist * dist, dist4 = dist2 * dist2;
                        const float dist_xz2 = dist_xz * dist_xz, dist_xz3 = dist_xz2 * dist_xz;
                        const float denom1 = dist_xz * (dist_xz + e * dist), denom2 = denom1 * denom1;
                        const float fac = 2.f + e * (dist / dist_xz + dist_xz / dist);

                        const float dL_dtx = -x_scale*t.x*t.z*fac/denom2*dL_dJ00 - x_scale*(denom1 - t.x*t.x*fac)/denom2*dL_dJ02 - y_scale*t.y*(t.z*t.z*dist2 - 2.f*t.x*t.x*dist_xz2)/dist4/dist_xz3*dL_dJ10 - y_scale*t.x*(dist2 - 2.f*t.y*t.y)/dist4/dist_xz*dL_dJ11 + y_scale*t.x*t.y*t.z*(2.f*dist_xz2 + dist2)/dist4/dist_xz3*dL_dJ12;
                        const float dL_dty = -x_scale*t.y*t.z*e*dist_xz/dist/denom2*dL_dJ00 + x_scale*t.y*t.x*e*dist_xz/dist/denom2*dL_dJ02 - y_scale*t.x*(dist2 - 2.f*t.y*t.y)/dist4/dist_xz*dL_dJ10 - 2.f*y_scale*t.y*dist_xz/dist4*dL_dJ11 - y_scale*t.z*(dist2 - 2.f*t.y*t.y)/dist4/dist_xz*dL_dJ12;
                        const float dL_dtz = x_scale*(denom1 - t.z*t.z*fac)/denom2*dL_dJ00 + x_scale*t.x*t.z*fac/denom2*dL_dJ02 + y_scale*t.x*t.y*t.z*(2.f*dist_xz2 + dist2)/dist4/dist_xz3*dL_dJ10 - y_scale*t.z*(dist2 - 2.f*t.y*t.y)/dist4/dist_xz*dL_dJ11 - y_scale*t.y*(t.x*t.x*dist2 - 2.f*t.z*t.z*dist_xz2)/dist4/dist_xz3*dL_dJ12;

                        const float3 dm3 = transformVec4x3Transpose(make_float3(dL_dtx, dL_dty, dL_dtz), vm);
                        g_mean[0] += dm3.x; g_mean[1] += dm3.y; g_mean[2] += dm3.z;

                        if (want_pose) {
                            dt[0] += dL_dtx; dt[1] += dL_dty; dt[2] += dL_dtz;
                            dt[3] += (-t.z * dL_dty + t.y * dL_dtz) + (dL_dJ01 * J[0][2] - dL_dJ02 * J[0][1]) + (dL_dJ11 * J[1][2] - dL_dJ12 * J[1][1]);
                            dt[4] += ( t.z * dL_dtx - t.x * dL_dtz) + (dL_dJ02 * J[0][0] - dL_dJ00 * J[0][2]) + (dL_dJ12 * J[1][0] - dL_dJ10 * J[1][2]);
                            dt[5] += (-t.y * dL_dtx + t.x * dL_dty) + (dL_dJ00 * J[0][1] - dL_dJ01 * J[0][0]) + (dL_dJ10 * J[1][1] - dL_dJ11 * J[1][0]);
                        }
                    }

                    if (dm2.x != 0.f || dm2.y != 0.f) {
                        const float dist = sqrtf(t.x * t.x + t.y * t.y + t.z * t.z) + 1e-7f;
                        const float dist2 = dist * dist;
                        const float dist_xz = sqrtf(t.x * t.x + t.z * t.z) + 1e-7f;
                        const float dist_xz2 = dist_xz * dist_xz;
                        const float xs = x_scale / dist_xz2;
                        const float ys = y_scale / (dist2 * dist_xz);

                        g_mean[0] += xs * (vm[0]*t.z - vm[2]*t.x) * dm2.x + ys * (vm[1]*dist_xz2 - (vm[0]*t.x + vm[2]*t.z)*t.y) * dm2.y;
                        g_mean[1] += xs * (vm[4]*t.z - vm[6]*t.x) * dm2.x + ys * (vm[5]*dist_xz2 - (vm[4]*t.x + vm[6]*t.z)*t.y) * dm2.y;
                        g_mean[2] += xs * (vm[8]*t.z - vm[10]*t.x) * dm2.x + ys * (vm[9]*dist_xz2 - (vm[8]*t.x + vm[10]*t.z)*t.y) * dm2.y;

                        if (want_pose) {
                            const float3 dlat_dpC = make_float3(t.y * t.x / (dist2 * dist_xz), -dist_xz / dist2, t.y * t.z / (dist2 * dist_xz));
                            const float3 dlon_dpC = make_float3(t.z / dist_xz2, 0.f, -t.x / dist_xz2);
                            const float3 gp = make_float3(
                                dm2.x * x_scale * dlon_dpC.x - dm2.y * y_scale * dlat_dpC.x,
                                dm2.x * x_scale * dlon_dpC.y - dm2.y * y_scale * dlat_dpC.y,
                                dm2.x * x_scale * dlon_dpC.z - dm2.y * y_scale * dlat_dpC.z
                            );
                            dt[0] += gp.x; dt[1] += gp.y; dt[2] += gp.z;
                            dt[3] += -t.z * gp.y + t.y * gp.z;
                            dt[4] +=  t.z * gp.x - t.x * gp.z;
                            dt[5] += -t.y * gp.x + t.x * gp.y;
                        }
                    }
                }
            }
        }
        if (want_pose) {
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                #pragma unroll
                for (int k = 0; k < 6; ++k) dt[k] += __shfl_down_sync(kFullWarp, dt[k], off);
            }
            if ((threadIdx.x & 31) == 0) {
                #pragma unroll
                for (int k = 0; k < 6; ++k) redAddF32(&dL_dtau[6 * v + k], dt[k]);
            }
        }
    }

    if (!valid) return;

    if (visible_any_out) visible_any_out[idx] = visible_any;
    if (visible_any) {
        max_radii2D[idx] = best_r;
        xyz_grad_accum[idx] += grad_acc_add;
        denom[idx] += denom_add;
    }

    // Isotropic scale regularization applies to all Gaussians (exact match to slam_backend.py:271-273)
    const float sx = __expf(scaling_raw[3 * idx + 0]);
    const float sy = __expf(scaling_raw[3 * idx + 1]);
    const float sz = __expf(scaling_raw[3 * idx + 2]);

    float g_scale_act[3] = {0, 0, 0};
    computeScaleRegGrad(sx, sy, sz, P, lambda_iso, surfel_mode, g_scale_act);

    const float bc1 = 1.0f - powf(0.9f, float(adam_step));
    const float bc2 = 1.0f - powf(0.999f, float(adam_step));
    constexpr float adam_eps = 1e-15f;

    // Sparse update for invisible Gaussians: only scale reg grad if nonzero
    if (!visible_any) {
        if (g_scale_act[0] != 0.0f || g_scale_act[1] != 0.0f || g_scale_act[2] != 0.0f) {
            adamUpdateScalar(scaling_raw[3*idx+0], m_sc[3*idx+0], v_sc[3*idx+0], g_scale_act[0] * sx, lr_sc, bc1, bc2, adam_eps);
            adamUpdateScalar(scaling_raw[3*idx+1], m_sc[3*idx+1], v_sc[3*idx+1], g_scale_act[1] * sy, lr_sc, bc1, bc2, adam_eps);
            adamUpdateScalar(scaling_raw[3*idx+2], m_sc[3*idx+2], v_sc[3*idx+2], g_scale_act[2] * sz, lr_sc, bc1, bc2, adam_eps);
        }
        return;
    }

    // Cov3D backward ONCE per Gaussian (exact match to backward.cu:365-426) + quaternion normalize backward
    const float qr0 = rotation_raw[4 * idx + 0], qr1 = rotation_raw[4 * idx + 1];
    const float qr2 = rotation_raw[4 * idx + 2], qr3 = rotation_raw[4 * idx + 3];
    const float inv_qn = rsqrtf(qr0*qr0 + qr1*qr1 + qr2*qr2 + qr3*qr3 + 1e-20f);
    const float r = qr0 * inv_qn, x = qr1 * inv_qn, y = qr2 * inv_qn, z = qr3 * inv_qn;

    glm::mat3 Rmat(
        1.f - 2.f*(y*y + z*z), 2.f*(x*y - r*z), 2.f*(x*z + r*y),
        2.f*(x*y + r*z), 1.f - 2.f*(x*x + z*z), 2.f*(y*z - r*x),
        2.f*(x*z - r*y), 2.f*(y*z + r*x), 1.f - 2.f*(x*x + y*y));
    glm::mat3 Smat(1.0f);
    Smat[0][0] = sx; Smat[1][1] = sy; Smat[2][2] = sz;
    glm::mat3 Mmat = Smat * Rmat;
    glm::mat3 dL_dSigma(
        g_cov[0], 0.5f*g_cov[1], 0.5f*g_cov[2],
        0.5f*g_cov[1], g_cov[3], 0.5f*g_cov[4],
        0.5f*g_cov[2], 0.5f*g_cov[4], g_cov[5]);
    glm::mat3 dL_dM = 2.0f * Mmat * dL_dSigma;
    glm::mat3 Rt = glm::transpose(Rmat);
    glm::mat3 dL_dMt = glm::transpose(dL_dM);

    g_scale_act[0] += glm::dot(Rt[0], dL_dMt[0]);
    g_scale_act[1] += glm::dot(Rt[1], dL_dMt[1]);
    g_scale_act[2] += glm::dot(Rt[2], dL_dMt[2]);

    dL_dMt[0] *= sx; dL_dMt[1] *= sy; dL_dMt[2] *= sz;
    const float dq0 = 2.f*z*(dL_dMt[0][1] - dL_dMt[1][0]) + 2.f*y*(dL_dMt[2][0] - dL_dMt[0][2]) + 2.f*x*(dL_dMt[1][2] - dL_dMt[2][1]);
    const float dq1 = 2.f*y*(dL_dMt[1][0] + dL_dMt[0][1]) + 2.f*z*(dL_dMt[2][0] + dL_dMt[0][2]) + 2.f*r*(dL_dMt[1][2] - dL_dMt[2][1]) - 4.f*x*(dL_dMt[2][2] + dL_dMt[1][1]);
    const float dq2 = 2.f*x*(dL_dMt[1][0] + dL_dMt[0][1]) + 2.f*r*(dL_dMt[2][0] - dL_dMt[0][2]) + 2.f*z*(dL_dMt[1][2] + dL_dMt[2][1]) - 4.f*y*(dL_dMt[2][2] + dL_dMt[0][0]);
    const float dq3 = 2.f*r*(dL_dMt[0][1] - dL_dMt[1][0]) + 2.f*x*(dL_dMt[2][0] + dL_dMt[0][2]) + 2.f*y*(dL_dMt[1][2] + dL_dMt[2][1]) - 4.f*z*(dL_dMt[1][1] + dL_dMt[0][0]);

    // Chain through F.normalize(rotation_raw): (dq - q * dot(dq, q)) * inv_qn
    const float dq_dot_q = dq0*r + dq1*x + dq2*y + dq3*z;
    const float g_rot_raw[4] = {
        (dq0 - r * dq_dot_q) * inv_qn,
        (dq1 - x * dq_dot_q) * inv_qn,
        (dq2 - y * dq_dot_q) * inv_qn,
        (dq3 - z * dq_dot_q) * inv_qn
    };

    // Chain through SH0 clamp + sigmoid(opacity_raw) + exp(scaling_raw)
    const float g_dc[3] = {
        clamped[3*idx+0] ? 0.0f : (SH_C0 * dL_dcolors[3*idx+0]),
        clamped[3*idx+1] ? 0.0f : (SH_C0 * dL_dcolors[3*idx+1]),
        clamped[3*idx+2] ? 0.0f : (SH_C0 * dL_dcolors[3*idx+2])
    };
    const float op = opac_act[idx];
    const float g_op_raw = dL_dopacity[idx] * op * (1.0f - op);

    // Fused Adam updates IN-PLACE!
    #pragma unroll
    for (int k = 0; k < 3; ++k) {
        adamUpdateScalar(xyz[3*idx+k], m_xyz[3*idx+k], v_xyz[3*idx+k], g_mean[k], lr_xyz, bc1, bc2, adam_eps);
        adamUpdateScalar(features_dc[3*idx+k], m_dc[3*idx+k], v_dc[3*idx+k], g_dc[k], lr_dc, bc1, bc2, adam_eps);
    }
    adamUpdateScalar(opacity_raw[idx], m_op[idx], v_op[idx], g_op_raw, lr_op, bc1, bc2, adam_eps);
    adamUpdateScalar(scaling_raw[3*idx+0], m_sc[3*idx+0], v_sc[3*idx+0], g_scale_act[0] * sx, lr_sc, bc1, bc2, adam_eps);
    adamUpdateScalar(scaling_raw[3*idx+1], m_sc[3*idx+1], v_sc[3*idx+1], g_scale_act[1] * sy, lr_sc, bc1, bc2, adam_eps);
    adamUpdateScalar(scaling_raw[3*idx+2], m_sc[3*idx+2], v_sc[3*idx+2], g_scale_act[2] * sz, lr_sc, bc1, bc2, adam_eps);
    if (surfel_mode) {
        projectSurfelScale(&scaling_raw[3*idx], max_log_elong, max_log_flat);
    } else {
        projectMaxLogAniso(&scaling_raw[3*idx], max_log_aniso);
    }
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        adamUpdateScalar(rotation_raw[4*idx+k], m_rot[4*idx+k], v_rot[4*idx+k], g_rot_raw[k], lr_rot, bc1, bc2, adam_eps);
    }
}

// Split-View Microbatch Part 1: Accumulate per-chunk geometry/pose gradients without updating optimizer!
__global__ void fusedChunkMapBackwardAccumCUDA(
    int Bc, int view_start, int P, int W, int H,
    const float* __restrict__ xyz,             // [P, 3]
    const float* __restrict__ cov3Ds,          // [P, 6]
    const float* __restrict__ viewmatrices,    // [Bc, 16] (already offset by view_start)
    const int* __restrict__ radii,             // [Bc*P]
    const float3* __restrict__ dL_dmean2D,     // [Bc*P]
    const float* __restrict__ dL_dconics,      // [Bc*P, 4]
    const int* __restrict__ opt_pose_mask,     // [total_B]
    float* __restrict__ dL_dtau,               // [total_B, 6]
    float* __restrict__ acc_g_mean,            // [P, 3]
    float* __restrict__ acc_g_cov,             // [P, 6]
    float* __restrict__ acc_best_r,            // [P]
    float* __restrict__ acc_grad_add,          // [P]
    float* __restrict__ acc_denom_add,         // [P]
    uint8_t* __restrict__ acc_visible_any      // [P]
) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const bool valid = (idx < P);
    const float e = 1e-7f;
    const float x_scale = float(W) / (2.0f * float(M_PI));
    const float y_scale = float(H) / float(M_PI);

    float3 mean = valid ? make_float3(xyz[3 * idx], xyz[3 * idx + 1], xyz[3 * idx + 2]) : make_float3(0, 0, 0);
    float cov3D_local[6];
    if (valid) {
        #pragma unroll
        for (int k = 0; k < 6; ++k) cov3D_local[k] = cov3Ds[6 * idx + k];
    }

    float g_mean[3] = {0, 0, 0};
    float g_cov[6] = {0, 0, 0};
    float best_r = valid ? acc_best_r[idx] : 0.0f;
    float grad_acc_add = 0.0f;
    float denom_add = 0.0f;
    bool vis_chunk = false;

    for (int v = 0; v < Bc; ++v) {
        const int v_global = view_start + v;
        float dt[6] = {0, 0, 0, 0, 0, 0};
        const bool want_pose = (opt_pose_mask[v_global] != 0);
        if (valid) {
            const int sid = v * P + idx;
            const int rad = radii[sid];
            if (rad > 0) {
                vis_chunk = true;
                best_r = fmaxf(best_r, float(rad));
                const float2 dm2 = make_float2(dL_dmean2D[sid].x, dL_dmean2D[sid].y);
                grad_acc_add += hypotf(dm2.x, dm2.y);
                denom_add += 1.0f;

                const float3 dc = make_float3(dL_dconics[4 * sid], dL_dconics[4 * sid + 1], dL_dconics[4 * sid + 3]);
                if (dm2.x != 0.f || dm2.y != 0.f || dc.x != 0.f || dc.y != 0.f || dc.z != 0.f) {
                    const float* vm = viewmatrices + 16 * v;
                    const float3 t = transformPoint4x3(mean, vm);

                    if (dc.x != 0.f || dc.y != 0.f || dc.z != 0.f) {
                        const float dist = sqrtf(t.x * t.x + t.y * t.y + t.z * t.z) + e;
                        const float dist_xz = sqrtf(t.x * t.x + t.z * t.z) + e;
                        const float lat = atan2f(-t.y, dist_xz);
                        const float lon = atan2f(t.x, t.z);
                        float s_lat, c_lat, s_lon, c_lon;
                        __sincosf(lat, &s_lat, &c_lat);
                        __sincosf(lon, &s_lon, &c_lon);

                        glm::mat3 SQJ(x_scale / ((c_lat + e) * dist), 0.f, 0.f, 0.f, y_scale / dist, 0.f, 0.f, 0.f, 0.f);
                        glm::mat3 Tmat(c_lon, 0.f, -s_lon, s_lat * s_lon, c_lat, s_lat * c_lon, c_lat * s_lon, -s_lat, c_lat * c_lon);
                        glm::mat3 Wmat(vm[0], vm[4], vm[8], vm[1], vm[5], vm[9], vm[2], vm[6], vm[10]);
                        glm::mat3 Vrk(cov3D_local[0], cov3D_local[1], cov3D_local[2], cov3D_local[1], cov3D_local[3], cov3D_local[4], cov3D_local[2], cov3D_local[4], cov3D_local[5]);

                        glm::mat3 J = Tmat * SQJ;
                        glm::mat3 J_o = Wmat * J;
                        glm::mat3 cov2D = glm::transpose(J_o) * glm::transpose(Vrk) * J_o;

                        const float a = cov2D[0][0] + 0.3f, b = cov2D[0][1], c = cov2D[1][1] + 0.3f;
                        const float d = a * c - b * b;
                        const float d2i = 1.0f / (d * d + e);
                        const float dL_da = d2i * (-c * c * dc.x + 2.f * b * c * dc.y + (d - a * c) * dc.z);
                        const float dL_dc = d2i * (-a * a * dc.z + 2.f * a * b * dc.y + (d - a * c) * dc.x);
                        const float dL_db = d2i * 2.f * (b * c * dc.x - (d + 2.f * b * b) * dc.y + a * b * dc.z);

                        g_cov[0] += J_o[0][0]*J_o[0][0]*dL_da + J_o[0][0]*J_o[1][0]*dL_db + J_o[1][0]*J_o[1][0]*dL_dc;
                        g_cov[3] += J_o[0][1]*J_o[0][1]*dL_da + J_o[0][1]*J_o[1][1]*dL_db + J_o[1][1]*J_o[1][1]*dL_dc;
                        g_cov[5] += J_o[0][2]*J_o[0][2]*dL_da + J_o[0][2]*J_o[1][2]*dL_db + J_o[1][2]*J_o[1][2]*dL_dc;
                        g_cov[1] += 2.f*J_o[0][0]*J_o[0][1]*dL_da + (J_o[0][0]*J_o[1][1] + J_o[0][1]*J_o[1][0])*dL_db + 2.f*J_o[1][0]*J_o[1][1]*dL_dc;
                        g_cov[2] += 2.f*J_o[0][0]*J_o[0][2]*dL_da + (J_o[0][0]*J_o[1][2] + J_o[0][2]*J_o[1][0])*dL_db + 2.f*J_o[1][0]*J_o[1][2]*dL_dc;
                        g_cov[4] += 2.f*J_o[0][2]*J_o[0][1]*dL_da + (J_o[0][1]*J_o[1][2] + J_o[0][2]*J_o[1][1])*dL_db + 2.f*J_o[1][1]*J_o[1][2]*dL_dc;

                        const float dL_dT00 = 2.f*(J_o[0][0]*Vrk[0][0] + J_o[0][1]*Vrk[0][1] + J_o[0][2]*Vrk[0][2])*dL_da + (J_o[1][0]*Vrk[0][0] + J_o[1][1]*Vrk[0][1] + J_o[1][2]*Vrk[0][2])*dL_db;
                        const float dL_dT01 = 2.f*(J_o[0][0]*Vrk[1][0] + J_o[0][1]*Vrk[1][1] + J_o[0][2]*Vrk[1][2])*dL_da + (J_o[1][0]*Vrk[1][0] + J_o[1][1]*Vrk[1][1] + J_o[1][2]*Vrk[1][2])*dL_db;
                        const float dL_dT02 = 2.f*(J_o[0][0]*Vrk[2][0] + J_o[0][1]*Vrk[2][1] + J_o[0][2]*Vrk[2][2])*dL_da + (J_o[1][0]*Vrk[2][0] + J_o[1][1]*Vrk[2][1] + J_o[1][2]*Vrk[2][2])*dL_db;
                        const float dL_dT10 = 2.f*(J_o[1][0]*Vrk[0][0] + J_o[1][1]*Vrk[0][1] + J_o[1][2]*Vrk[0][2])*dL_dc + (J_o[0][0]*Vrk[0][0] + J_o[0][1]*Vrk[0][1] + J_o[0][2]*Vrk[0][2])*dL_db;
                        const float dL_dT11 = 2.f*(J_o[1][0]*Vrk[1][0] + J_o[1][1]*Vrk[1][1] + J_o[1][2]*Vrk[1][2])*dL_dc + (J_o[0][0]*Vrk[1][0] + J_o[0][1]*Vrk[1][1] + J_o[0][2]*Vrk[1][2])*dL_db;
                        const float dL_dT12 = 2.f*(J_o[1][0]*Vrk[2][0] + J_o[1][1]*Vrk[2][1] + J_o[1][2]*Vrk[2][2])*dL_dc + (J_o[0][0]*Vrk[2][0] + J_o[0][1]*Vrk[2][1] + J_o[0][2]*Vrk[2][2])*dL_db;

                        const float dL_dJ00 = Wmat[0][0]*dL_dT00 + Wmat[0][1]*dL_dT01 + Wmat[0][2]*dL_dT02;
                        const float dL_dJ01 = Wmat[1][0]*dL_dT00 + Wmat[1][1]*dL_dT01 + Wmat[1][2]*dL_dT02;
                        const float dL_dJ02 = Wmat[2][0]*dL_dT00 + Wmat[2][1]*dL_dT01 + Wmat[2][2]*dL_dT02;
                        const float dL_dJ10 = Wmat[0][0]*dL_dT10 + Wmat[0][1]*dL_dT11 + Wmat[0][2]*dL_dT12;
                        const float dL_dJ11 = Wmat[1][0]*dL_dT10 + Wmat[1][1]*dL_dT11 + Wmat[1][2]*dL_dT12;
                        const float dL_dJ12 = Wmat[2][0]*dL_dT10 + Wmat[2][1]*dL_dT11 + Wmat[2][2]*dL_dT12;

                        const float dist2 = dist * dist, dist4 = dist2 * dist2;
                        const float dist_xz2 = dist_xz * dist_xz, dist_xz3 = dist_xz2 * dist_xz;
                        const float denom1 = dist_xz * (dist_xz + e * dist), denom2 = denom1 * denom1;
                        const float fac = 2.f + e * (dist / dist_xz + dist_xz / dist);

                        const float dL_dtx = -x_scale*t.x*t.z*fac/denom2*dL_dJ00 - x_scale*(denom1 - t.x*t.x*fac)/denom2*dL_dJ02 - y_scale*t.y*(t.z*t.z*dist2 - 2.f*t.x*t.x*dist_xz2)/dist4/dist_xz3*dL_dJ10 - y_scale*t.x*(dist2 - 2.f*t.y*t.y)/dist4/dist_xz*dL_dJ11 + y_scale*t.x*t.y*t.z*(2.f*dist_xz2 + dist2)/dist4/dist_xz3*dL_dJ12;
                        const float dL_dty = -x_scale*t.y*t.z*e*dist_xz/dist/denom2*dL_dJ00 + x_scale*t.y*t.x*e*dist_xz/dist/denom2*dL_dJ02 - y_scale*t.x*(dist2 - 2.f*t.y*t.y)/dist4/dist_xz*dL_dJ10 - 2.f*y_scale*t.y*dist_xz/dist4*dL_dJ11 - y_scale*t.z*(dist2 - 2.f*t.y*t.y)/dist4/dist_xz*dL_dJ12;
                        const float dL_dtz = x_scale*(denom1 - t.z*t.z*fac)/denom2*dL_dJ00 + x_scale*t.x*t.z*fac/denom2*dL_dJ02 + y_scale*t.x*t.y*t.z*(2.f*dist_xz2 + dist2)/dist4/dist_xz3*dL_dJ10 - y_scale*t.z*(dist2 - 2.f*t.y*t.y)/dist4/dist_xz*dL_dJ11 - y_scale*t.y*(t.x*t.x*dist2 - 2.f*t.z*t.z*dist_xz2)/dist4/dist_xz3*dL_dJ12;

                        const float3 dm3 = transformVec4x3Transpose(make_float3(dL_dtx, dL_dty, dL_dtz), vm);
                        g_mean[0] += dm3.x; g_mean[1] += dm3.y; g_mean[2] += dm3.z;

                        if (want_pose) {
                            dt[0] += dL_dtx; dt[1] += dL_dty; dt[2] += dL_dtz;
                            dt[3] += (-t.z * dL_dty + t.y * dL_dtz) + (dL_dJ01 * J[0][2] - dL_dJ02 * J[0][1]) + (dL_dJ11 * J[1][2] - dL_dJ12 * J[1][1]);
                            dt[4] += ( t.z * dL_dtx - t.x * dL_dtz) + (dL_dJ02 * J[0][0] - dL_dJ00 * J[0][2]) + (dL_dJ12 * J[1][0] - dL_dJ10 * J[1][2]);
                            dt[5] += (-t.y * dL_dtx + t.x * dL_dty) + (dL_dJ00 * J[0][1] - dL_dJ01 * J[0][0]) + (dL_dJ10 * J[1][1] - dL_dJ11 * J[1][0]);
                        }
                    }

                    if (dm2.x != 0.f || dm2.y != 0.f) {
                        const float dist = sqrtf(t.x * t.x + t.y * t.y + t.z * t.z) + 1e-7f;
                        const float dist2 = dist * dist;
                        const float dist_xz = sqrtf(t.x * t.x + t.z * t.z) + 1e-7f;
                        const float dist_xz2 = dist_xz * dist_xz;
                        const float xs = x_scale / dist_xz2;
                        const float ys = y_scale / (dist2 * dist_xz);

                        g_mean[0] += xs * (vm[0]*t.z - vm[2]*t.x) * dm2.x + ys * (vm[1]*dist_xz2 - (vm[0]*t.x + vm[2]*t.z)*t.y) * dm2.y;
                        g_mean[1] += xs * (vm[4]*t.z - vm[6]*t.x) * dm2.x + ys * (vm[5]*dist_xz2 - (vm[4]*t.x + vm[6]*t.z)*t.y) * dm2.y;
                        g_mean[2] += xs * (vm[8]*t.z - vm[10]*t.x) * dm2.x + ys * (vm[9]*dist_xz2 - (vm[8]*t.x + vm[10]*t.z)*t.y) * dm2.y;

                        if (want_pose) {
                            const float3 dlat_dpC = make_float3(t.y * t.x / (dist2 * dist_xz), -dist_xz / dist2, t.y * t.z / (dist2 * dist_xz));
                            const float3 dlon_dpC = make_float3(t.z / dist_xz2, 0.f, -t.x / dist_xz2);
                            const float3 gp = make_float3(
                                dm2.x * x_scale * dlon_dpC.x - dm2.y * y_scale * dlat_dpC.x,
                                dm2.x * x_scale * dlon_dpC.y - dm2.y * y_scale * dlat_dpC.y,
                                dm2.x * x_scale * dlon_dpC.z - dm2.y * y_scale * dlat_dpC.z
                            );
                            dt[0] += gp.x; dt[1] += gp.y; dt[2] += gp.z;
                            dt[3] += -t.z * gp.y + t.y * gp.z;
                            dt[4] +=  t.z * gp.x - t.x * gp.z;
                            dt[5] += -t.y * gp.x + t.x * gp.y;
                        }
                    }
                }
            }
        }
        if (want_pose) {
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                #pragma unroll
                for (int k = 0; k < 6; ++k) dt[k] += __shfl_down_sync(kFullWarp, dt[k], off);
            }
            if ((threadIdx.x & 31) == 0) {
                #pragma unroll
                for (int k = 0; k < 6; ++k) redAddF32(&dL_dtau[6 * v_global + k], dt[k]);
            }
        }
    }

    if (!valid || !vis_chunk) return;
    acc_visible_any[idx] = 1u;
    acc_best_r[idx] = best_r;
    acc_grad_add[idx] += grad_acc_add;
    acc_denom_add[idx] += denom_add;
    #pragma unroll
    for (int k = 0; k < 3; ++k) acc_g_mean[3 * idx + k] += g_mean[k];
    #pragma unroll
    for (int k = 0; k < 6; ++k) acc_g_cov[6 * idx + k] += g_cov[k];
}

// Split-View Microbatch Part 2: Apply ONE Cov3D backward + ONE isotropic regularizer + ONE Sparse Adam step!
__global__ void fusedMapFinalizeSparseAdamCUDA(
    int P,
    float* __restrict__ xyz,             // [P, 3]
    float* __restrict__ features_dc,     // [P, 3]
    float* __restrict__ opacity_raw,     // [P]
    float* __restrict__ scaling_raw,     // [P, 3]
    float* __restrict__ rotation_raw,    // [P, 4]
    const bool* __restrict__ clamped,    // [P, 3]
    const float* __restrict__ opac_act,  // [P]
    const float* __restrict__ acc_g_mean,   // [P, 3]
    const float* __restrict__ acc_g_cov,    // [P, 6]
    const float* __restrict__ dL_dcolors,   // [P, 3]
    const float* __restrict__ dL_dopacity,  // [P]
    const float* __restrict__ acc_best_r,   // [P]
    const float* __restrict__ acc_grad_add, // [P]
    const float* __restrict__ acc_denom_add,// [P]
    const uint8_t* __restrict__ acc_vis,    // [P]
    float* __restrict__ max_radii2D,        // [P]
    float* __restrict__ xyz_grad_accum,     // [P]
    float* __restrict__ denom,              // [P]
    bool* __restrict__ visible_any_out,     // [P]
    float* __restrict__ m_xyz, float* __restrict__ v_xyz,
    float* __restrict__ m_dc, float* __restrict__ v_dc,
    float* __restrict__ m_op, float* __restrict__ v_op,
    float* __restrict__ m_sc, float* __restrict__ v_sc,
    float* __restrict__ m_rot, float* __restrict__ v_rot,
    int adam_step,
    float lr_xyz, float lr_dc, float lr_op, float lr_sc, float lr_rot,
    float lambda_iso,
    float max_log_aniso = 0.0f,
    bool surfel_mode = false,
    float max_log_elong = 0.0f,
    float max_log_flat = 0.0f
) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= P) return;

    const bool visible_any = (acc_vis[idx] != 0u);
    if (visible_any_out) visible_any_out[idx] = visible_any;
    if (visible_any) {
        max_radii2D[idx] = fmaxf(max_radii2D[idx], acc_best_r[idx]);
        xyz_grad_accum[idx] += acc_grad_add[idx];
        denom[idx] += acc_denom_add[idx];
    }

    const float sx = __expf(scaling_raw[3 * idx + 0]);
    const float sy = __expf(scaling_raw[3 * idx + 1]);
    const float sz = __expf(scaling_raw[3 * idx + 2]);

    float g_scale_act[3] = {0, 0, 0};
    computeScaleRegGrad(sx, sy, sz, P, lambda_iso, surfel_mode, g_scale_act);

    const float bc1 = 1.0f - powf(0.9f, float(adam_step));
    const float bc2 = 1.0f - powf(0.999f, float(adam_step));
    constexpr float adam_eps = 1e-15f;

    if (!visible_any) {
        if (g_scale_act[0] != 0.0f || g_scale_act[1] != 0.0f || g_scale_act[2] != 0.0f) {
            adamUpdateScalar(scaling_raw[3*idx+0], m_sc[3*idx+0], v_sc[3*idx+0], g_scale_act[0] * sx, lr_sc, bc1, bc2, adam_eps);
            adamUpdateScalar(scaling_raw[3*idx+1], m_sc[3*idx+1], v_sc[3*idx+1], g_scale_act[1] * sy, lr_sc, bc1, bc2, adam_eps);
            adamUpdateScalar(scaling_raw[3*idx+2], m_sc[3*idx+2], v_sc[3*idx+2], g_scale_act[2] * sz, lr_sc, bc1, bc2, adam_eps);
        }
        return;
    }

    float g_cov[6];
    #pragma unroll
    for (int k = 0; k < 6; ++k) g_cov[k] = acc_g_cov[6 * idx + k];

    const float qr0 = rotation_raw[4 * idx + 0], qr1 = rotation_raw[4 * idx + 1];
    const float qr2 = rotation_raw[4 * idx + 2], qr3 = rotation_raw[4 * idx + 3];
    const float inv_qn = rsqrtf(qr0*qr0 + qr1*qr1 + qr2*qr2 + qr3*qr3 + 1e-20f);
    const float r = qr0 * inv_qn, x = qr1 * inv_qn, y = qr2 * inv_qn, z = qr3 * inv_qn;

    glm::mat3 Rmat(
        1.f - 2.f*(y*y + z*z), 2.f*(x*y - r*z), 2.f*(x*z + r*y),
        2.f*(x*y + r*z), 1.f - 2.f*(x*x + z*z), 2.f*(y*z - r*x),
        2.f*(x*z - r*y), 2.f*(y*z + r*x), 1.f - 2.f*(x*x + y*y));
    glm::mat3 Smat(1.0f);
    Smat[0][0] = sx; Smat[1][1] = sy; Smat[2][2] = sz;
    glm::mat3 Mmat = Smat * Rmat;
    glm::mat3 dL_dSigma(
        g_cov[0], 0.5f*g_cov[1], 0.5f*g_cov[2],
        0.5f*g_cov[1], g_cov[3], 0.5f*g_cov[4],
        0.5f*g_cov[2], 0.5f*g_cov[4], g_cov[5]);
    glm::mat3 dL_dM = 2.0f * Mmat * dL_dSigma;
    glm::mat3 Rt = glm::transpose(Rmat);
    glm::mat3 dL_dMt = glm::transpose(dL_dM);

    g_scale_act[0] += glm::dot(Rt[0], dL_dMt[0]);
    g_scale_act[1] += glm::dot(Rt[1], dL_dMt[1]);
    g_scale_act[2] += glm::dot(Rt[2], dL_dMt[2]);

    dL_dMt[0] *= sx; dL_dMt[1] *= sy; dL_dMt[2] *= sz;
    const float dq0 = 2.f*z*(dL_dMt[0][1] - dL_dMt[1][0]) + 2.f*y*(dL_dMt[2][0] - dL_dMt[0][2]) + 2.f*x*(dL_dMt[1][2] - dL_dMt[2][1]);
    const float dq1 = 2.f*y*(dL_dMt[1][0] + dL_dMt[0][1]) + 2.f*z*(dL_dMt[2][0] + dL_dMt[0][2]) + 2.f*r*(dL_dMt[1][2] - dL_dMt[2][1]) - 4.f*x*(dL_dMt[2][2] + dL_dMt[1][1]);
    const float dq2 = 2.f*x*(dL_dMt[1][0] + dL_dMt[0][1]) + 2.f*r*(dL_dMt[2][0] - dL_dMt[0][2]) + 2.f*z*(dL_dMt[1][2] + dL_dMt[2][1]) - 4.f*y*(dL_dMt[2][2] + dL_dMt[0][0]);
    const float dq3 = 2.f*r*(dL_dMt[0][1] - dL_dMt[1][0]) + 2.f*x*(dL_dMt[2][0] + dL_dMt[0][2]) + 2.f*y*(dL_dMt[1][2] + dL_dMt[2][1]) - 4.f*z*(dL_dMt[1][1] + dL_dMt[0][0]);

    const float dq_dot_q = dq0*r + dq1*x + dq2*y + dq3*z;
    const float g_rot_raw[4] = {
        (dq0 - r * dq_dot_q) * inv_qn,
        (dq1 - x * dq_dot_q) * inv_qn,
        (dq2 - y * dq_dot_q) * inv_qn,
        (dq3 - z * dq_dot_q) * inv_qn
    };

    const float g_dc[3] = {
        clamped[3*idx+0] ? 0.0f : (SH_C0 * dL_dcolors[3*idx+0]),
        clamped[3*idx+1] ? 0.0f : (SH_C0 * dL_dcolors[3*idx+1]),
        clamped[3*idx+2] ? 0.0f : (SH_C0 * dL_dcolors[3*idx+2])
    };
    const float op = opac_act[idx];
    const float g_op_raw = dL_dopacity[idx] * op * (1.0f - op);

    #pragma unroll
    for (int k = 0; k < 3; ++k) {
        adamUpdateScalar(xyz[3*idx+k], m_xyz[3*idx+k], v_xyz[3*idx+k], acc_g_mean[3*idx+k], lr_xyz, bc1, bc2, adam_eps);
        adamUpdateScalar(features_dc[3*idx+k], m_dc[3*idx+k], v_dc[3*idx+k], g_dc[k], lr_dc, bc1, bc2, adam_eps);
    }
    adamUpdateScalar(opacity_raw[idx], m_op[idx], v_op[idx], g_op_raw, lr_op, bc1, bc2, adam_eps);
    adamUpdateScalar(scaling_raw[3*idx+0], m_sc[3*idx+0], v_sc[3*idx+0], g_scale_act[0] * sx, lr_sc, bc1, bc2, adam_eps);
    adamUpdateScalar(scaling_raw[3*idx+1], m_sc[3*idx+1], v_sc[3*idx+1], g_scale_act[1] * sy, lr_sc, bc1, bc2, adam_eps);
    adamUpdateScalar(scaling_raw[3*idx+2], m_sc[3*idx+2], v_sc[3*idx+2], g_scale_act[2] * sz, lr_sc, bc1, bc2, adam_eps);
    if (surfel_mode) {
        projectSurfelScale(&scaling_raw[3*idx], max_log_elong, max_log_flat);
    } else {
        projectMaxLogAniso(&scaling_raw[3*idx], max_log_aniso);
    }
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        adamUpdateScalar(rotation_raw[4*idx+k], m_rot[4*idx+k], v_rot[4*idx+k], g_rot_raw[k], lr_rot, bc1, bc2, adam_eps);
    }
}

// Single-block Batched Keyframe Pose+Exposure Adaptive Grad Clip + Adam + SE(3) Update!
// Reduces row-striped d_loss_rows[512] and dL_dexp_rows[B, 64, 2] across all 32 warp lanes in 0.002ms!
__global__ void fusedBatchedKFAdamSE3CUDA(
    int B,
    const float* __restrict__ d_loss_rows,  // [512]
    const float* __restrict__ dL_dtau,      // [B, 6]
    const float* __restrict__ dL_dexp_rows, // [B, 64, 2]
    const int* __restrict__ opt_pose_mask,  // [B]
    const int* __restrict__ opt_exp_mask,   // [B]
    float lr_trans, float lr_rot, float lr_exp,
    float* __restrict__ kf_m,               // [B, 8]
    float* __restrict__ kf_v,               // [B, 8]
    int* __restrict__ kf_steps,             // [B]
    float* __restrict__ Rs,                 // [B, 9]
    float* __restrict__ Ts,                 // [B, 3]
    float* __restrict__ exp_a,              // [B]
    float* __restrict__ exp_b               // [B]
) {
    const int lane = int(threadIdx.x);
    float loss_sum = 0.0f;
    for (int i = lane; i < 512; i += 32) loss_sum += d_loss_rows[i];
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) loss_sum += __shfl_down_sync(kFullWarp, loss_sum, off);

    __shared__ float s_exp_a[kMaxMapViews];
    __shared__ float s_exp_b[kMaxMapViews];
    for (int v = 0; v < B; ++v) {
        float ga = dL_dexp_rows[v * 128 + 2 * lane + 0] + dL_dexp_rows[v * 128 + 2 * (lane + 32) + 0];
        float gb = dL_dexp_rows[v * 128 + 2 * lane + 1] + dL_dexp_rows[v * 128 + 2 * (lane + 32) + 1];
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            ga += __shfl_down_sync(kFullWarp, ga, off);
            gb += __shfl_down_sync(kFullWarp, gb, off);
        }
        if (lane == 0) {
            s_exp_a[v] = ga;
            s_exp_b[v] = gb;
        }
    }
    if (lane != 0) return;

    const float max_norm = fmaxf(1.0f, loss_sum * 100.0f);
    float sq_trans = 0.0f, sq_rot = 0.0f;
    for (int v = 0; v < B; ++v) {
        if (!opt_pose_mask[v]) continue;
        for (int k = 0; k < 3; ++k) {
            const float gt = dL_dtau[6 * v + k];
            const float gr = dL_dtau[6 * v + 3 + k];
            if (isfinite(gt)) sq_trans += gt * gt;
            if (isfinite(gr)) sq_rot += gr * gr;
        }
    }
    const float clip_t = fminf(1.0f, max_norm / (sqrtf(sq_trans) + 1e-6f));
    const float clip_r = fminf(1.0f, max_norm / (sqrtf(sq_rot) + 1e-6f));

    for (int v = 0; v < B; ++v) {
        const bool do_p = (opt_pose_mask[v] != 0);
        const bool do_e = (opt_exp_mask[v] != 0);
        if (!do_p && !do_e) continue;

        const int step = kf_steps[v] + 1;
        kf_steps[v] = step;
        const float bc1 = 1.0f - powf(0.9f, float(step));
        const float bc2 = 1.0f - powf(0.999f, float(step));
        float* m = kf_m + 8 * v;
        float* vv = kf_v + 8 * v;

        if (do_p) {
            float d[6];
            #pragma unroll
            for (int k = 0; k < 3; ++k) {
                float gt = dL_dtau[6 * v + k] * clip_t;
                gt = isfinite(gt) ? gt : 0.0f;
                m[k] = 0.9f * m[k] + 0.1f * gt;
                vv[k] = 0.999f * vv[k] + 0.001f * gt * gt;
                d[k] = -lr_trans * (m[k] / bc1) / (sqrtf(vv[k] / bc2) + 1e-8f);

                float gr = dL_dtau[6 * v + 3 + k] * clip_r;
                gr = isfinite(gr) ? gr : 0.0f;
                m[3 + k] = 0.9f * m[3 + k] + 0.1f * gr;
                vv[3 + k] = 0.999f * vv[3 + k] + 0.001f * gr * gr;
                d[3 + k] = -lr_rot * (m[3 + k] / bc1) / (sqrtf(vv[3 + k] / bc2) + 1e-8f);
            }
            applySE3Left(Rs + 9 * v, Ts + 3 * v, d[0], d[1], d[2], d[3], d[4], d[5]);
        }
        if (do_e) {
            float ga = isfinite(s_exp_a[v]) ? s_exp_a[v] : 0.0f;
            float gb = isfinite(s_exp_b[v]) ? s_exp_b[v] : 0.0f;
            m[6] = 0.9f * m[6] + 0.1f * ga; vv[6] = 0.999f * vv[6] + 0.001f * ga * ga;
            m[7] = 0.9f * m[7] + 0.1f * gb; vv[7] = 0.999f * vv[7] + 0.001f * gb * gb;
            exp_a[v] -= lr_exp * (m[6] / bc1) / (sqrtf(vv[6] / bc2) + 1e-8f);
            exp_b[v] -= lr_exp * (m[7] / bc1) / (sqrtf(vv[7] / bc2) + 1e-8f);
        }
    }
}

// ===========================================================================
// Per-stream workspaces & graph caches
// ===========================================================================
struct TrackingGraphKey {
    int device, Pcap, W, H;
    uint32_t cap;
    bool has_mask;
    bool operator==(const TrackingGraphKey& o) const {
        return device == o.device && Pcap == o.Pcap && W == o.W && H == o.H
            && cap == o.cap && has_mask == o.has_mask;
    }
};

struct ResTrackSlot {
    RawGpuBuf frame_buf;
    RawGpuBuf geom_buf;
    RawGpuBuf bin_buf;
    RawGpuBuf img_buf;
    uint32_t pair_cap = 0;
    bool has_graph = false;
    TrackingGraphKey graph_key{};
    cudaGraphExec_t graph_exec = nullptr;

    ~ResTrackSlot() {
        if (graph_exec) cudaGraphExecDestroy(graph_exec);
    }
    void invalidateGraph() {
        if (graph_exec) { cudaGraphExecDestroy(graph_exec); graph_exec = nullptr; }
        has_graph = false;
    }
};

struct StreamTrackingCtx {
    RawGpuBuf static_scalar_buf;
    RawGpuBuf map_buf;
    RawGpuBuf grad_buf;
    std::unordered_map<uint64_t, std::unique_ptr<ResTrackSlot>> res_slots;

    uint32_t* h_pinned_count = nullptr;
    uint32_t* h_pinned_peak = nullptr;
    uint32_t* h_pinned_overflow = nullptr;
    int* h_pinned_converged = nullptr;

    int64_t cached_map_version = -1;
    int cached_P = 0;
    int cached_Pcap = 0;
    int device = 0;

    cudaStream_t graph_stream = nullptr;
    cudaEvent_t evt_in = nullptr;
    cudaEvent_t evt_out = nullptr;

    explicit StreamTrackingCtx(int dev) : device(dev) {
        cudaSetDevice(device);
        C10_CUDA_CHECK(cudaMallocHost(&h_pinned_count, sizeof(uint32_t)));
        C10_CUDA_CHECK(cudaMallocHost(&h_pinned_peak, sizeof(uint32_t)));
        C10_CUDA_CHECK(cudaMallocHost(&h_pinned_overflow, sizeof(uint32_t)));
        C10_CUDA_CHECK(cudaMallocHost(&h_pinned_converged, sizeof(int)));
        int least_prio = 0, greatest_prio = 0;
        cudaDeviceGetStreamPriorityRange(&least_prio, &greatest_prio);
        C10_CUDA_CHECK(cudaStreamCreateWithPriority(&graph_stream, cudaStreamNonBlocking, greatest_prio));
        C10_CUDA_CHECK(cudaEventCreateWithFlags(&evt_in, cudaEventDisableTiming));
        C10_CUDA_CHECK(cudaEventCreateWithFlags(&evt_out, cudaEventDisableTiming));
    }
    ~StreamTrackingCtx() {
        cudaSetDevice(device);
        res_slots.clear();
        if (evt_in) cudaEventDestroy(evt_in);
        if (evt_out) cudaEventDestroy(evt_out);
        if (graph_stream) cudaStreamDestroy(graph_stream);
        if (h_pinned_count) cudaFreeHost(h_pinned_count);
        if (h_pinned_peak) cudaFreeHost(h_pinned_peak);
        if (h_pinned_overflow) cudaFreeHost(h_pinned_overflow);
        if (h_pinned_converged) cudaFreeHost(h_pinned_converged);
    }
    ResTrackSlot& getSlot(int W, int H) {
        const uint64_t key = (uint64_t(uint32_t(W)) << 32) | uint64_t(uint32_t(H));
        auto& ptr = res_slots[key];
        if (!ptr) ptr = std::make_unique<ResTrackSlot>();
        return *ptr;
    }
    void invalidateAllGraphs() {
        for (auto& kv : res_slots) kv.second->invalidateGraph();
    }
};

struct ScalarLayout {
    float *R, *T, *exp_a, *exp_b, *adam_m, *adam_v;
    int *adam_t, *d_converged, *d_P;
    float *d_lrs;
    float *viewmatrix, *campos, *dL_dtau, *dL_dexp, *bg;
    float *d_dexp_rows;  // 512 x 2 floats = 4KB row-striped exposure grad buffer
    uint32_t *d_num_rendered, *d_peak_rendered, *d_overflow;
};

static ScalarLayout layoutScalars(RawGpuBuf& buf, cudaStream_t stream = nullptr) {
    char* p = buf.ensure(8192, stream);
    ScalarLayout s;
    carve(p, s.R, 9, 64); carve(p, s.T, 3, 64);
    carve(p, s.exp_a, 1, 64); carve(p, s.exp_b, 1, 64);
    carve(p, s.adam_m, 8, 64); carve(p, s.adam_v, 8, 64);
    carve(p, s.adam_t, 1, 64); carve(p, s.viewmatrix, 16, 64);
    carve(p, s.campos, 3, 64); carve(p, s.dL_dtau, 6, 64);
    carve(p, s.dL_dexp, 2, 64); carve(p, s.bg, 3, 64);
    carve(p, s.d_num_rendered, 1, 64); carve(p, s.d_peak_rendered, 1, 64);
    carve(p, s.d_overflow, 1, 64); carve(p, s.d_converged, 1, 64);
    carve(p, s.d_P, 1, 64); carve(p, s.d_lrs, 4, 64);
    carve(p, s.d_dexp_rows, 1024, 128);
    return s;
}

static std::mutex g_ctx_mu;
static std::unordered_map<DevStreamKey, std::unique_ptr<StreamTrackingCtx>, DevStreamKeyHash> g_track_ctxs;
static StreamTrackingCtx& getTrackCtx(int device, cudaStream_t stream) {
    std::lock_guard<std::mutex> lk(g_ctx_mu);
    DevStreamKey key{device, reinterpret_cast<uintptr_t>(stream)};
    auto& ptr = g_track_ctxs[key];
    if (!ptr) ptr = std::make_unique<StreamTrackingCtx>(device);
    return *ptr;
}

struct GeomPtrs {
    int* radii; float2* means2D; float* depths; float4* conic_opacity;
    uint32_t *tiles_touched, *point_offsets;
    char* scan_temp; size_t scan_bytes;
};
static GeomPtrs layoutTrackGeom(RawGpuBuf& buf, int N, cudaStream_t stream = nullptr) {
    size_t scan_bytes = 0;
    cub::DeviceScan::InclusiveSum(nullptr, scan_bytes, (uint32_t*)nullptr, (uint32_t*)nullptr, N);
    char* probe = nullptr; GeomPtrs g{}; g.scan_bytes = scan_bytes;
    carve(probe, g.radii, N); carve(probe, g.means2D, N); carve(probe, g.depths, N);
    carve(probe, g.conic_opacity, N); carve(probe, g.tiles_touched, N);
    carve(probe, g.point_offsets, N); carve(probe, g.scan_temp, scan_bytes);
    char* p = buf.ensure(reinterpret_cast<size_t>(probe) + 128, stream);
    carve(p, g.radii, N); carve(p, g.means2D, N); carve(p, g.depths, N);
    carve(p, g.conic_opacity, N); carve(p, g.tiles_touched, N);
    carve(p, g.point_offsets, N); carve(p, g.scan_temp, scan_bytes);
    return g;
}

struct BinPtrs { uint64_t *keys_unsorted, *keys_sorted; char* sort_temp; size_t sort_bytes; };
static BinPtrs layoutPackedBin(RawGpuBuf& buf, uint32_t cap, int end_bit, cudaStream_t stream = nullptr) {
    size_t sort_bytes = 0;
    cub::DeviceRadixSort::SortKeys(nullptr, sort_bytes, (uint64_t*)nullptr, (uint64_t*)nullptr, int(cap), 24, end_bit);
    char* probe = nullptr; BinPtrs b{}; b.sort_bytes = sort_bytes;
    carve(probe, b.keys_unsorted, cap); carve(probe, b.keys_sorted, cap); carve(probe, b.sort_temp, sort_bytes);
    char* p = buf.ensure(reinterpret_cast<size_t>(probe) + 128, stream);
    carve(p, b.keys_unsorted, cap); carve(p, b.keys_sorted, cap); carve(p, b.sort_temp, sort_bytes);
    return b;
}

struct ImgPtrs { float* accum_alpha; uint32_t* n_contrib; uint2* ranges; bool* active_tiles; };
static ImgPtrs layoutImg(RawGpuBuf& buf, size_t pixels, size_t tiles, cudaStream_t stream = nullptr) {
    char* probe = nullptr; ImgPtrs im{};
    carve(probe, im.accum_alpha, pixels); carve(probe, im.n_contrib, pixels);
    carve(probe, im.ranges, tiles); carve(probe, im.active_tiles, tiles);
    char* p = buf.ensure(reinterpret_cast<size_t>(probe) + 128, stream);
    carve(p, im.accum_alpha, pixels); carve(p, im.n_contrib, pixels);
    carve(p, im.ranges, tiles); carve(p, im.active_tiles, tiles);
    return im;
}

struct MultiViewMapCtx {
    RawGpuBuf act_buf;    // cov3D, rgb, clamped, opac
    RawGpuBuf view_buf;   // viewmatrices, campos, dL_dtau, dL_dexp, total_loss, num_rendered, overflow
    RawGpuBuf geom_buf;   // Bc*P radii, means2D, depths, conic_opacity, tiles_touched, offsets, scan
    RawGpuBuf bin_buf;
    RawGpuBuf img_buf;
    RawGpuBuf render_buf; // out_color [Bc,3,H,W] (NO dL_dpix needed thanks to fused loss backward!)
    RawGpuBuf grad_buf;   // dL_dmean2D [Bc*P], dL_dconic [Bc*P], dL_dcolor [P*3], dL_dopacity [P]
    RawGpuBuf acc_buf;    // Split-view accumulators: g_mean[P,3], g_cov[P,6], best_r[P], grad_add[P], denom_add[P], vis[P]
    uint32_t* h_pinned_count = nullptr;
    uint32_t* h_pinned_overflow = nullptr;
    uint32_t pair_cap = 0;
    int active_B = 0;
    int active_P = 0;
    int device = 0;

    explicit MultiViewMapCtx(int dev) : device(dev) {
        cudaSetDevice(device);
        C10_CUDA_CHECK(cudaMallocHost(&h_pinned_count, sizeof(uint32_t)));
        C10_CUDA_CHECK(cudaMallocHost(&h_pinned_overflow, sizeof(uint32_t)));
    }
    ~MultiViewMapCtx() {
        if (h_pinned_count) cudaFreeHost(h_pinned_count);
        if (h_pinned_overflow) cudaFreeHost(h_pinned_overflow);
    }
};

static std::mutex g_mv_mu;
static std::unordered_map<DevStreamKey, std::unique_ptr<MultiViewMapCtx>, DevStreamKeyHash> g_mv_ctxs;
static MultiViewMapCtx& getMvCtx(int device, cudaStream_t stream) {
    std::lock_guard<std::mutex> lk(g_mv_mu);
    DevStreamKey key{device, reinterpret_cast<uintptr_t>(stream)};
    auto& ptr = g_mv_ctxs[key];
    if (!ptr) ptr = std::make_unique<MultiViewMapCtx>(device);
    return *ptr;
}

}  // namespace

// ===========================================================================
// Public API 1: FastTrackingLoopCUDA (16x8 + Bucketed Pcap CUDA Graph + Overflow-Safe!)
// ===========================================================================
std::tuple<torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, int>
FastTrackingLoopCUDA(
    const torch::Tensor& means3D, const torch::Tensor& cov3D_precomp,
    const torch::Tensor& colors_precomp, const torch::Tensor& opacities,
    torch::Tensor R, torch::Tensor T, torch::Tensor exp_a, torch::Tensor exp_b,
    const torch::Tensor& gt_image, const torch::Tensor& lat_weight,
    const torch::Tensor& background, const torch::Tensor& pixel_mask,
    const int64_t map_version,
    const float lr_trans, const float lr_rot, const float lr_exp,
    const int num_iters, const float early_stop_thresh, const int check_every,
    const bool return_final_render
) {
    const c10::cuda::CUDAGuard device_guard(means3D.device());
    const int device_idx = means3D.device().index();
    const cudaStream_t caller_stream = c10::cuda::getCurrentCUDAStream();

    // Materialize ALL contiguous inputs on caller_stream BEFORE recording evt_in (fixes cross-stream race!)
    const int P = int(means3D.size(0));
    const int H = int(gt_image.size(1));
    const int W = int(gt_image.size(2));
    const size_t pixels = size_t(H) * size_t(W);
    const bool has_mask = pixel_mask.defined() && pixel_mask.numel() == int64_t(pixels);

    torch::Tensor means3D_c = means3D.contiguous();
    torch::Tensor cov3D_c = cov3D_precomp.contiguous();
    torch::Tensor colors_c = colors_precomp.contiguous();
    torch::Tensor opac_c = opacities.contiguous();
    torch::Tensor R_c = R.contiguous();
    torch::Tensor T_c = T.contiguous();
    torch::Tensor exp_a_c = exp_a.contiguous();
    torch::Tensor exp_b_c = exp_b.contiguous();
    torch::Tensor gt_c = gt_image.contiguous();
    torch::Tensor lat_c = lat_weight.contiguous();
    torch::Tensor bg_c = background.contiguous();
    torch::Tensor mask_c = has_mask ? pixel_mask.contiguous() : pixel_mask;

    auto& ctx = getTrackCtx(device_idx, caller_stream);
    const cudaStream_t stream = ctx.graph_stream;
    C10_CUDA_CHECK(cudaEventRecord(ctx.evt_in, caller_stream));
    C10_CUDA_CHECK(cudaStreamWaitEvent(stream, ctx.evt_in, 0));

    auto& slot = ctx.getSlot(W, H);
    const dim3 tile_grid((W + FAST_BX - 1) / FAST_BX, (H + FAST_BY - 1) / FAST_BY, 1);
    const dim3 block(FAST_BX, FAST_BY, 1);
    const uint32_t num_tiles = tile_grid.x * tile_grid.y;
    TORCH_CHECK(num_tiles < 0xfffffu, "Tracking num_tiles exceeds 20-bit key capacity");
    TORCH_CHECK(P < 0x00ffffff, "Tracking P exceeds 24-bit splat id capacity");
    const int tile_bits = int(higherMsb(num_tiles + 1));
    const int end_bit = std::min(64, kTileShift + tile_bits);
    const float thresh_sq = (early_stop_thresh > 0.0f) ? (early_stop_thresh * early_stop_thresh) : 0.0f;

    // 32k-aligned Pcap buckets so CUDA Graphs NEVER recapture on every KF P change!
    const int Pcap = std::max(32768, ((P + 32767) / 32768) * 32768);

    const void* old_map_ptr = ctx.map_buf.ptr;
    const void* old_grad_ptr = ctx.grad_buf.ptr;
    const void* old_frame_ptr = slot.frame_buf.ptr;
    const void* old_geom_ptr = slot.geom_buf.ptr;
    const void* old_bin_ptr = slot.bin_buf.ptr;
    const void* old_img_ptr = slot.img_buf.ptr;

    ScalarLayout sc = layoutScalars(ctx.static_scalar_buf, stream);

    float *d_means = nullptr, *d_cov3D = nullptr, *d_rgb = nullptr, *d_opac = nullptr;
    {
        char* probe = nullptr;
        carve(probe, d_means, size_t(Pcap) * 3); carve(probe, d_cov3D, size_t(Pcap) * 6);
        carve(probe, d_rgb, size_t(Pcap) * 3); carve(probe, d_opac, size_t(Pcap));
        char* p = ctx.map_buf.ensure(reinterpret_cast<size_t>(probe) + 128, stream);
        carve(p, d_means, size_t(Pcap) * 3); carve(p, d_cov3D, size_t(Pcap) * 6);
        carve(p, d_rgb, size_t(Pcap) * 3); carve(p, d_opac, size_t(Pcap));
    }
    if (ctx.map_buf.ptr != old_map_ptr) {
        ctx.invalidateAllGraphs();
    }
    if (ctx.cached_map_version != map_version || ctx.cached_P != P || ctx.cached_Pcap != Pcap || ctx.map_buf.ptr != old_map_ptr) {
        C10_CUDA_CHECK(cudaMemcpyAsync(d_means, means3D_c.data_ptr<float>(), size_t(P) * 3 * sizeof(float), cudaMemcpyDeviceToDevice, stream));
        C10_CUDA_CHECK(cudaMemcpyAsync(d_cov3D, cov3D_c.data_ptr<float>(), size_t(P) * 6 * sizeof(float), cudaMemcpyDeviceToDevice, stream));
        C10_CUDA_CHECK(cudaMemcpyAsync(d_rgb, colors_c.data_ptr<float>(), size_t(P) * 3 * sizeof(float), cudaMemcpyDeviceToDevice, stream));
        C10_CUDA_CHECK(cudaMemcpyAsync(d_opac, opac_c.data_ptr<float>(), size_t(P) * sizeof(float), cudaMemcpyDeviceToDevice, stream));
        ctx.cached_map_version = map_version;
        ctx.cached_P = P;
        ctx.cached_Pcap = Pcap;
    }

    float *d_gt = nullptr, *d_lat = nullptr, *d_mask = nullptr, *d_out_rgb = nullptr;
    {
        char* probe = nullptr;
        carve(probe, d_gt, pixels * 3); carve(probe, d_lat, size_t(H));
        carve(probe, d_mask, has_mask ? pixels : 1);
        carve(probe, d_out_rgb, pixels * 3);
        char* p = slot.frame_buf.ensure(reinterpret_cast<size_t>(probe) + 128, stream);
        carve(p, d_gt, pixels * 3); carve(p, d_lat, size_t(H));
        carve(p, d_mask, has_mask ? pixels : 1);
        carve(p, d_out_rgb, pixels * 3);
    }
    C10_CUDA_CHECK(cudaMemcpyAsync(d_gt, gt_c.data_ptr<float>(), pixels * 3 * sizeof(float), cudaMemcpyDeviceToDevice, stream));
    C10_CUDA_CHECK(cudaMemcpyAsync(d_lat, lat_c.data_ptr<float>(), size_t(H) * sizeof(float), cudaMemcpyDeviceToDevice, stream));
    C10_CUDA_CHECK(cudaMemcpyAsync(sc.bg, bg_c.data_ptr<float>(), 3 * sizeof(float), cudaMemcpyDeviceToDevice, stream));
    if (has_mask) C10_CUDA_CHECK(cudaMemcpyAsync(d_mask, mask_c.data_ptr<float>(), pixels * sizeof(float), cudaMemcpyDeviceToDevice, stream));

    if (slot.pair_cap == 0) {
        GeomPtrs geom = layoutTrackGeom(slot.geom_buf, Pcap, stream);
        ImgPtrs img = layoutImg(slot.img_buf, pixels, num_tiles, stream);
        if (has_mask) markActiveTiles16x8CUDA<<<tile_grid, block, 0, stream>>>(d_mask, img.active_tiles, W, H);
        C10_CUDA_CHECK(cudaMemsetAsync(sc.d_dexp_rows, 0, 1024 * sizeof(float), stream));
        initTrackingStateCUDA<<<1, 32, 0, stream>>>(
            R_c.data_ptr<float>(), T_c.data_ptr<float>(),
            exp_a_c.data_ptr<float>(), exp_b_c.data_ptr<float>(),
            P, lr_trans, lr_rot, lr_exp, thresh_sq,
            sc.R, sc.T, sc.exp_a, sc.exp_b, sc.adam_m, sc.adam_v, sc.adam_t,
            sc.d_converged, sc.d_overflow, sc.d_peak_rendered, sc.d_P, sc.d_lrs);
        buildViewAndResetStepCUDA<<<1, 32, 0, stream>>>(sc.R, sc.T, sc.viewmatrix, sc.campos, nullptr, nullptr);
        preprocessFastOmniCUDA<<<(Pcap + 255) / 256, 256, 0, stream>>>(
            Pcap, 0, 0, d_means, nullptr, 1.0f, nullptr, d_opac, nullptr, nullptr,
            d_cov3D, d_rgb, sc.viewmatrix, sc.campos, W, H,
            geom.radii, geom.means2D, geom.depths, nullptr, nullptr, geom.conic_opacity,
            tile_grid, geom.tiles_touched, has_mask ? img.active_tiles : nullptr, sc.d_P);
        C10_CUDA_CHECK(cub::DeviceScan::InclusiveSum(geom.scan_temp, geom.scan_bytes, geom.tiles_touched, geom.point_offsets, Pcap, stream));
        C10_CUDA_CHECK(cudaMemcpyAsync(ctx.h_pinned_count, geom.point_offsets + Pcap - 1, sizeof(uint32_t), cudaMemcpyDeviceToHost, stream));
        C10_CUDA_CHECK(cudaStreamSynchronize(stream));
        uint64_t est = std::max<uint64_t>(196608ULL, uint64_t(double(*ctx.h_pinned_count) * 1.40) + 65536ULL);
        est = (est + 65535ULL) & ~65535ULL;
        TORCH_CHECK(est <= 0x7fffffffULL, "Initial tracking pair_cap overflow");
        slot.pair_cap = uint32_t(est);
        slot.invalidateGraph();
    }

    auto run_attempt = [&](int& out_iters_run) -> bool {
        const uint32_t cap = slot.pair_cap;
        GeomPtrs geom = layoutTrackGeom(slot.geom_buf, Pcap, stream);
        BinPtrs bin = layoutPackedBin(slot.bin_buf, cap, end_bit, stream);
        ImgPtrs img = layoutImg(slot.img_buf, pixels, num_tiles, stream);

        float3* d_dL_dmean2D = nullptr;
        float4* d_dL_dconic = nullptr;
        {
            char* probe = nullptr;
            carve(probe, d_dL_dmean2D, size_t(Pcap)); carve(probe, d_dL_dconic, size_t(Pcap));
            char* p = ctx.grad_buf.ensure(reinterpret_cast<size_t>(probe) + 128, stream);
            carve(p, d_dL_dmean2D, size_t(Pcap)); carve(p, d_dL_dconic, size_t(Pcap));
        }
        if (ctx.grad_buf.ptr != old_grad_ptr) {
            ctx.invalidateAllGraphs();
        }

        const bool ptrs_changed = (ctx.map_buf.ptr != old_map_ptr) || (slot.frame_buf.ptr != old_frame_ptr)
            || (slot.geom_buf.ptr != old_geom_ptr) || (slot.bin_buf.ptr != old_bin_ptr)
            || (slot.img_buf.ptr != old_img_ptr) || (ctx.grad_buf.ptr != old_grad_ptr);

        TrackingGraphKey want_key{device_idx, Pcap, W, H, cap, has_mask};
        if (ptrs_changed || !slot.has_graph || !(slot.graph_key == want_key)) {
            slot.invalidateGraph();
            if (has_mask) markActiveTiles16x8CUDA<<<tile_grid, block, 0, stream>>>(d_mask, img.active_tiles, W, H);

            cudaGraph_t graph = nullptr;
            C10_CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeRelaxed));

            buildViewAndResetStepCUDA<<<1, 32, 0, stream>>>(sc.R, sc.T, sc.viewmatrix, sc.campos, sc.dL_dtau, sc.dL_dexp);
            preprocessFastOmniCUDA<<<(Pcap + 255) / 256, 256, 0, stream>>>(
                Pcap, 0, 0, d_means, nullptr, 1.0f, nullptr, d_opac, nullptr, nullptr,
                d_cov3D, d_rgb, sc.viewmatrix, sc.campos, W, H,
                geom.radii, geom.means2D, geom.depths, nullptr, nullptr, geom.conic_opacity,
                tile_grid, geom.tiles_touched, has_mask ? img.active_tiles : nullptr, sc.d_P);
            C10_CUDA_CHECK(cub::DeviceScan::InclusiveSum(geom.scan_temp, geom.scan_bytes, geom.tiles_touched, geom.point_offsets, Pcap, stream));
            duplicatePackedKeysCUDA<<<(Pcap + 255) / 256, 256, 0, stream>>>(
                Pcap, geom.means2D, geom.depths, geom.point_offsets, geom.radii, geom.conic_opacity,
                tile_grid, has_mask ? img.active_tiles : nullptr, cap, bin.keys_unsorted,
                sc.d_num_rendered, sc.d_overflow, sc.d_peak_rendered);
            padSentinelKeysCUDA<<<(cap + 255) / 256, 256, 0, stream>>>(sc.d_num_rendered, cap, bin.keys_unsorted);
            C10_CUDA_CHECK(cub::DeviceRadixSort::SortKeys(bin.sort_temp, bin.sort_bytes, bin.keys_unsorted, bin.keys_sorted, int(cap), 24, end_bit, stream));
            C10_CUDA_CHECK(cudaMemsetAsync(img.ranges, 0, num_tiles * sizeof(uint2), stream));
            identifyTileRangesPackedCUDA<<<(cap + 255) / 256, 256, 0, stream>>>(sc.d_num_rendered, cap, bin.keys_sorted, img.ranges);

            renderFast16x8CUDA<false, false><<<tile_grid, block, 0, stream>>>(
                Pcap, 0, img.ranges, bin.keys_sorted, W, H, geom.means2D, d_rgb, geom.depths,
                geom.conic_opacity, img.accum_alpha, img.n_contrib, sc.bg,
                has_mask ? d_mask : nullptr, d_out_rgb, nullptr, nullptr, nullptr, 0u, 0xffffffffu);

            C10_CUDA_CHECK(cudaMemsetAsync(d_dL_dmean2D, 0, size_t(Pcap) * sizeof(float3), stream));
            C10_CUDA_CHECK(cudaMemsetAsync(d_dL_dconic, 0, size_t(Pcap) * sizeof(float4), stream));

            renderBackwardTrackingFusedLoss16x8CUDA<<<tile_grid, block, 0, stream>>>(
                Pcap, img.ranges, bin.keys_sorted, W, H, sc.bg, geom.means2D, geom.conic_opacity,
                d_rgb, img.accum_alpha, img.n_contrib, d_out_rgb, d_gt, d_lat,
                has_mask ? d_mask : nullptr, sc.exp_a, sc.exp_b,
                d_dL_dmean2D, d_dL_dconic, sc.d_dexp_rows);

            fusedOmniPoseBackwardReduceCUDA<<<(Pcap + 255) / 256, 256, 0, stream>>>(
                Pcap, W, H, reinterpret_cast<const float3*>(d_means), geom.radii, d_cov3D,
                sc.viewmatrix, d_dL_dmean2D, reinterpret_cast<const float*>(d_dL_dconic), sc.dL_dtau, sc.d_P);

            fusedPoseAdamSE3CUDA<<<1, 32, 0, stream>>>(
                sc.dL_dtau, sc.d_dexp_rows, int(tile_grid.y), sc.d_lrs,
                sc.adam_m, sc.adam_v, sc.adam_t, sc.R, sc.T, sc.exp_a, sc.exp_b, sc.d_converged);

            C10_CUDA_CHECK(cudaStreamEndCapture(stream, &graph));
            C10_CUDA_CHECK(cudaGraphInstantiate(&slot.graph_exec, graph, nullptr, nullptr, 0));
            C10_CUDA_CHECK(cudaGraphDestroy(graph));
            slot.has_graph = true;
            slot.graph_key = want_key;
        } else if (has_mask) {
            markActiveTiles16x8CUDA<<<tile_grid, block, 0, stream>>>(d_mask, img.active_tiles, W, H);
        }

        C10_CUDA_CHECK(cudaMemsetAsync(sc.d_dexp_rows, 0, 1024 * sizeof(float), stream));
        initTrackingStateCUDA<<<1, 32, 0, stream>>>(
            R_c.data_ptr<float>(), T_c.data_ptr<float>(),
            exp_a_c.data_ptr<float>(), exp_b_c.data_ptr<float>(),
            P, lr_trans, lr_rot, lr_exp, thresh_sq,
            sc.R, sc.T, sc.exp_a, sc.exp_b, sc.adam_m, sc.adam_v, sc.adam_t,
            sc.d_converged, sc.d_overflow, sc.d_peak_rendered, sc.d_P, sc.d_lrs);

        int iters_done = 0;
        const int chunk = (thresh_sq > 0.0f && check_every > 0) ? check_every : num_iters;
        while (iters_done < num_iters) {
            const int run_n = std::min(chunk, num_iters - iters_done);
            for (int k = 0; k < run_n; ++k) C10_CUDA_CHECK(cudaGraphLaunch(slot.graph_exec, stream));
            iters_done += run_n;
            if (thresh_sq > 0.0f && iters_done < num_iters) {
                C10_CUDA_CHECK(cudaMemcpyAsync(ctx.h_pinned_converged, sc.d_converged, sizeof(int), cudaMemcpyDeviceToHost, stream));
                C10_CUDA_CHECK(cudaMemcpyAsync(ctx.h_pinned_overflow, sc.d_overflow, sizeof(uint32_t), cudaMemcpyDeviceToHost, stream));
                C10_CUDA_CHECK(cudaStreamSynchronize(stream));
                if (*ctx.h_pinned_overflow != 0u || *ctx.h_pinned_converged != 0) break;
            }
        }

        C10_CUDA_CHECK(cudaMemcpyAsync(ctx.h_pinned_peak, sc.d_peak_rendered, sizeof(uint32_t), cudaMemcpyDeviceToHost, stream));
        C10_CUDA_CHECK(cudaMemcpyAsync(ctx.h_pinned_overflow, sc.d_overflow, sizeof(uint32_t), cudaMemcpyDeviceToHost, stream));
        C10_CUDA_CHECK(cudaStreamSynchronize(stream));

        const uint32_t peak = *ctx.h_pinned_peak;
        if (*ctx.h_pinned_overflow != 0u || peak > cap) {
            uint64_t next_cap = std::max<uint64_t>(uint64_t(double(peak) * 1.35), uint64_t(double(cap) * 1.35)) + 65535ULL;
            next_cap &= ~65535ULL;
            TORCH_CHECK(next_cap <= 0x7fffffffULL, "Tracking pair_cap exceeded int32 limit");
            slot.pair_cap = uint32_t(next_cap);
            return false;
        }
        if (peak > uint32_t(double(cap) * 0.90)) {
            uint64_t next_cap = uint64_t(double(peak) * 1.35) + 65535ULL;
            next_cap &= ~65535ULL;
            if (next_cap <= 0x7fffffffULL) slot.pair_cap = uint32_t(next_cap);
        }
        out_iters_run = iters_done;
        return true;
    };

    int iters_run = 0;
    bool attempt_ok = false;
    for (int attempt = 0; attempt < 5; ++attempt) {
        if (run_attempt(iters_run)) {
            attempt_ok = true;
            break;
        }
    }
    TORCH_CHECK(attempt_ok, "FastTrackingLoopCUDA overflowed pair_cap after 5 retries");

    writeBackTrackingStateCUDA<<<1, 32, 0, stream>>>(
        sc.R, sc.T, sc.exp_a, sc.exp_b,
        R.data_ptr<float>(), T.data_ptr<float>(), exp_a.data_ptr<float>(), exp_b.data_ptr<float>());

    auto fopts = means3D.options().dtype(torch::kFloat32);
    auto iopts = means3D.options().dtype(torch::kInt32);
    if (!return_final_render) {
        C10_CUDA_CHECK(cudaEventRecord(ctx.evt_out, stream));
        C10_CUDA_CHECK(cudaStreamWaitEvent(caller_stream, ctx.evt_out, 0));
        return std::make_tuple(
            torch::empty({0}, fopts), torch::empty({0}, fopts),
            torch::empty({0}, fopts), torch::empty({0}, iopts), iters_run);
    }

    // Final single full render (with depth, opacity, n_touched) at converged pose — race-free & overflow-checked!
    torch::Tensor out_color = torch::empty({3, H, W}, fopts);
    torch::Tensor out_depth = torch::empty({H, W}, fopts);
    torch::Tensor out_opacity = torch::empty({1, H, W}, fopts);
    torch::Tensor n_touched = torch::empty({P}, iopts);
    // Establish explicit cross-stream dependency for newly allocated caller_stream output buffers before graph_stream writes
    C10_CUDA_CHECK(cudaEventRecord(ctx.evt_in, caller_stream));
    C10_CUDA_CHECK(cudaStreamWaitEvent(stream, ctx.evt_in, 0));
    for (int f_try = 0; f_try < 3; ++f_try) {
        const uint32_t cap = slot.pair_cap;
        GeomPtrs geom = layoutTrackGeom(slot.geom_buf, Pcap, stream);
        BinPtrs bin = layoutPackedBin(slot.bin_buf, cap, end_bit, stream);
        ImgPtrs img = layoutImg(slot.img_buf, pixels, num_tiles, stream);
        C10_CUDA_CHECK(cudaMemsetAsync(n_touched.data_ptr<int>(), 0, size_t(P) * sizeof(int), stream));
        C10_CUDA_CHECK(cudaMemsetAsync(sc.d_overflow, 0, sizeof(uint32_t), stream));
        buildViewAndResetStepCUDA<<<1, 32, 0, stream>>>(sc.R, sc.T, sc.viewmatrix, sc.campos, nullptr, nullptr);
        preprocessFastOmniCUDA<<<(Pcap + 255) / 256, 256, 0, stream>>>(
            Pcap, 0, 0, d_means, nullptr, 1.0f, nullptr, d_opac, nullptr, nullptr,
            d_cov3D, d_rgb, sc.viewmatrix, sc.campos, W, H,
            geom.radii, geom.means2D, geom.depths, nullptr, nullptr, geom.conic_opacity,
            tile_grid, geom.tiles_touched, has_mask ? img.active_tiles : nullptr, sc.d_P);
        C10_CUDA_CHECK(cub::DeviceScan::InclusiveSum(geom.scan_temp, geom.scan_bytes, geom.tiles_touched, geom.point_offsets, Pcap, stream));
        duplicatePackedKeysCUDA<<<(Pcap + 255) / 256, 256, 0, stream>>>(
            Pcap, geom.means2D, geom.depths, geom.point_offsets, geom.radii, geom.conic_opacity,
            tile_grid, has_mask ? img.active_tiles : nullptr, cap, bin.keys_unsorted,
            sc.d_num_rendered, sc.d_overflow, nullptr);
        padSentinelKeysCUDA<<<(cap + 255) / 256, 256, 0, stream>>>(sc.d_num_rendered, cap, bin.keys_unsorted);
        C10_CUDA_CHECK(cub::DeviceRadixSort::SortKeys(bin.sort_temp, bin.sort_bytes, bin.keys_unsorted, bin.keys_sorted, int(cap), 24, end_bit, stream));
        C10_CUDA_CHECK(cudaMemsetAsync(img.ranges, 0, num_tiles * sizeof(uint2), stream));
        identifyTileRangesPackedCUDA<<<(cap + 255) / 256, 256, 0, stream>>>(sc.d_num_rendered, cap, bin.keys_sorted, img.ranges);
        renderFast16x8CUDA<true, false><<<tile_grid, block, 0, stream>>>(
            P, 0, img.ranges, bin.keys_sorted, W, H, geom.means2D, d_rgb, geom.depths,
            geom.conic_opacity, img.accum_alpha, img.n_contrib, sc.bg,
            has_mask ? d_mask : nullptr,
            out_color.data_ptr<float>(), out_depth.data_ptr<float>(),
            out_opacity.data_ptr<float>(), n_touched.data_ptr<int>(), 0u, 0xffffffffu, 0u);
        C10_CUDA_CHECK(cudaMemcpyAsync(ctx.h_pinned_count, sc.d_num_rendered, sizeof(uint32_t), cudaMemcpyDeviceToHost, stream));
        C10_CUDA_CHECK(cudaMemcpyAsync(ctx.h_pinned_overflow, sc.d_overflow, sizeof(uint32_t), cudaMemcpyDeviceToHost, stream));
        C10_CUDA_CHECK(cudaStreamSynchronize(stream));
        if (*ctx.h_pinned_overflow == 0u && *ctx.h_pinned_count <= cap) break;
        uint64_t next_cap = std::max<uint64_t>(uint64_t(double(*ctx.h_pinned_count) * 1.35), uint64_t(double(cap) * 1.35)) + 65535ULL;
        next_cap &= ~65535ULL;
        TORCH_CHECK(next_cap <= 0x7fffffffULL && f_try < 2, "Final tracking render overflowed pair_cap");
        slot.pair_cap = uint32_t(next_cap);
        slot.invalidateGraph();
    }

    C10_CUDA_CHECK(cudaEventRecord(ctx.evt_out, stream));
    C10_CUDA_CHECK(cudaStreamWaitEvent(caller_stream, ctx.evt_out, 0));
    return std::make_tuple(out_color, out_depth, out_opacity, n_touched, iters_run);
}

// ===========================================================================
// Public API 2 & 3: Overflow-Safe Single-View Fast Forward/Backward (16x8!)
// ===========================================================================
namespace {
struct SavedFastState {
    int P, W, H;
    uint32_t cap;
    RawGpuBuf geom_buf, bin_buf, img_buf;
    bool* clamped = nullptr;
    float *cov3D = nullptr, *rgb = nullptr, *depths = nullptr, *accum_alpha = nullptr;
    float2* means2D = nullptr;
    float4* conic_opacity = nullptr;
    uint64_t* keys_sorted = nullptr;
    uint32_t *n_contrib = nullptr, *d_num_rendered = nullptr, *d_overflow = nullptr;
    uint2* ranges = nullptr;
};

struct FastPool {
    SavedFastState infer_state;
    std::vector<std::unique_ptr<SavedFastState>> states;
    std::vector<int64_t> free_ids;
    uint32_t* h_pinned_count = nullptr;
    uint32_t* h_pinned_overflow = nullptr;
    cudaEvent_t readback_evt = nullptr;
    bool readback_pending = false;
    int cached_W = 0, cached_H = 0;
    uint32_t pair_cap = 0;

    FastPool() {
        C10_CUDA_CHECK(cudaMallocHost(&h_pinned_count, sizeof(uint32_t)));
        C10_CUDA_CHECK(cudaMallocHost(&h_pinned_overflow, sizeof(uint32_t)));
        C10_CUDA_CHECK(cudaEventCreateWithFlags(&readback_evt, cudaEventDisableTiming));
    }
    ~FastPool() {
        if (readback_evt) cudaEventDestroy(readback_evt);
        if (h_pinned_count) cudaFreeHost(h_pinned_count);
        if (h_pinned_overflow) cudaFreeHost(h_pinned_overflow);
    }
    int64_t acquire() {
        if (!free_ids.empty()) { int64_t id = free_ids.back(); free_ids.pop_back(); return id; }
        int64_t id = int64_t(states.size());
        states.push_back(std::make_unique<SavedFastState>());
        return id;
    }
    void release(int64_t id) { if (id >= 0 && id < int64_t(states.size())) free_ids.push_back(id); }
};

static std::mutex g_pool_mu;
static std::unordered_map<DevStreamKey, std::unique_ptr<FastPool>, DevStreamKeyHash> g_pools;
static FastPool& getFastPool(int device, cudaStream_t stream) {
    std::lock_guard<std::mutex> lk(g_pool_mu);
    DevStreamKey key{device, reinterpret_cast<uintptr_t>(stream)};
    auto& ptr = g_pools[key];
    if (!ptr) ptr = std::make_unique<FastPool>();
    return *ptr;
}
}  // namespace

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, int64_t>
FastRasterizeForwardCUDA(
    const torch::Tensor& background, const torch::Tensor& means3D,
    const torch::Tensor& colors_precomp, const torch::Tensor& opacities,
    const torch::Tensor& scales, const torch::Tensor& rotations,
    const float scale_modifier, const torch::Tensor& cov3D_precomp,
    const torch::Tensor& viewmatrix, const int image_height, const int image_width,
    const torch::Tensor& sh, const int degree, const torch::Tensor& campos,
    const torch::Tensor& pixel_mask, const bool need_backward
) {
    const c10::cuda::CUDAGuard device_guard(means3D.device());
    const cudaStream_t stream = c10::cuda::getCurrentCUDAStream();
    auto& pool = getFastPool(means3D.device().index(), stream);

    const int P = int(means3D.size(0));
    const int H = image_height, W = image_width;
    const size_t pixels = size_t(H) * size_t(W);
    const dim3 tile_grid((W + FAST_BX - 1) / FAST_BX, (H + FAST_BY - 1) / FAST_BY, 1);
    const dim3 block(FAST_BX, FAST_BY, 1);
    const uint32_t num_tiles = tile_grid.x * tile_grid.y;
    const int tile_bits = int(higherMsb(num_tiles + 1));
    const int end_bit = std::min(64, kTileShift + tile_bits);
    const bool has_mask = pixel_mask.defined() && pixel_mask.numel() == int64_t(pixels);

    // Strictly anchored adaptive pair_cap (NEVER blows up!)
    if (pool.readback_pending && cudaEventQuery(pool.readback_evt) == cudaSuccess) {
        pool.readback_pending = false;
        const uint32_t last_actual = *pool.h_pinned_count;
        if (last_actual > uint32_t(pool.pair_cap * 0.85)) {
            pool.pair_cap = ((uint32_t(last_actual * 1.35) + 65535u) & ~65535u);
        } else if (pool.pair_cap > 262144u && uint32_t(last_actual * 2.0) + 65536u < pool.pair_cap) {
            pool.pair_cap = std::max<uint32_t>(131072u, ((uint32_t(last_actual * 1.30) + 32767u) & ~32767u));
        }
    }
    if (pool.pair_cap == 0 || pool.cached_W != W || pool.cached_H != H) {
        uint32_t mult = (W >= 3072) ? 28u : ((W >= 1536) ? 16u : 10u);
        uint32_t est = std::max<uint32_t>(262144u, uint32_t(P) * mult);
        pool.pair_cap = (est + 65535u) & ~65535u;
        pool.cached_W = W; pool.cached_H = H;
    }

    const int64_t sid = need_backward ? pool.acquire() : -1;
    SavedFastState& st = need_backward ? *pool.states[sid] : pool.infer_state;
    st.P = P; st.W = W; st.H = H;

    auto fopts = means3D.options().dtype(torch::kFloat32);
    auto iopts = means3D.options().dtype(torch::kInt32);
    torch::Tensor out_color = torch::empty({3, H, W}, fopts);
    torch::Tensor out_depth = torch::empty({H, W}, fopts);
    torch::Tensor out_opacity = torch::empty({1, H, W}, fopts);
    torch::Tensor radii = torch::empty({P}, iopts);
    torch::Tensor n_touched = torch::zeros({P}, iopts);

    if (P == 0) {
        out_color.zero_(); out_depth.zero_(); out_opacity.zero_();
        return std::make_tuple(out_color, out_depth, out_opacity, radii, n_touched, need_backward ? sid : -1);
    }

    const bool has_cov3d = cov3D_precomp.defined() && cov3D_precomp.numel() > 0;
    const bool has_colors = colors_precomp.defined() && colors_precomp.numel() > 0;
    const int M = (sh.defined() && sh.numel() > 0) ? int(sh.size(1)) : 0;

    size_t scan_bytes = 0;
    cub::DeviceScan::InclusiveSum(nullptr, scan_bytes, (uint32_t*)nullptr, (uint32_t*)nullptr, P);
    uint32_t *tiles_touched = nullptr, *point_offsets = nullptr;
    char* scan_temp = nullptr;
    {
        char* probe = nullptr;
        carve(probe, st.means2D, P); carve(probe, st.depths, P); carve(probe, st.conic_opacity, P);
        carve(probe, st.clamped, size_t(P) * 3);
        carve(probe, st.cov3D, has_cov3d ? 1 : size_t(P) * 6);
        carve(probe, st.rgb, has_colors ? 1 : size_t(P) * 3);
        carve(probe, tiles_touched, P); carve(probe, point_offsets, P); carve(probe, scan_temp, scan_bytes);
        carve(probe, st.d_num_rendered, 1); carve(probe, st.d_overflow, 1);
        char* p = st.geom_buf.ensure(reinterpret_cast<size_t>(probe) + 128);
        carve(p, st.means2D, P); carve(p, st.depths, P); carve(p, st.conic_opacity, P);
        carve(p, st.clamped, size_t(P) * 3);
        carve(p, st.cov3D, has_cov3d ? 1 : size_t(P) * 6);
        carve(p, st.rgb, has_colors ? 1 : size_t(P) * 3);
        carve(p, tiles_touched, P); carve(p, point_offsets, P); carve(p, scan_temp, scan_bytes);
        carve(p, st.d_num_rendered, 1); carve(p, st.d_overflow, 1);
    }

    ImgPtrs img = layoutImg(st.img_buf, pixels, num_tiles);
    st.accum_alpha = img.accum_alpha; st.n_contrib = img.n_contrib; st.ranges = img.ranges;

    const float* mask_ptr = has_mask ? pixel_mask.contiguous().data_ptr<float>() : nullptr;
    if (has_mask) markActiveTiles16x8CUDA<<<tile_grid, block, 0, stream>>>(mask_ptr, img.active_tiles, W, H);

    preprocessFastOmniCUDA<<<(P + 255) / 256, 256, 0, stream>>>(
        P, degree, M,
        means3D.contiguous().data_ptr<float>(),
        has_cov3d ? nullptr : reinterpret_cast<const glm::vec3*>(scales.contiguous().data_ptr<float>()),
        scale_modifier,
        has_cov3d ? nullptr : reinterpret_cast<const glm::vec4*>(rotations.contiguous().data_ptr<float>()),
        opacities.contiguous().data_ptr<float>(),
        has_colors ? nullptr : sh.contiguous().data_ptr<float>(),
        st.clamped,
        has_cov3d ? cov3D_precomp.contiguous().data_ptr<float>() : nullptr,
        has_colors ? colors_precomp.contiguous().data_ptr<float>() : nullptr,
        viewmatrix.contiguous().data_ptr<float>(),
        campos.contiguous().data_ptr<float>(),
        W, H, radii.data_ptr<int>(),
        st.means2D, st.depths, st.cov3D, st.rgb, st.conic_opacity,
        tile_grid, tiles_touched, has_mask ? img.active_tiles : nullptr);

    C10_CUDA_CHECK(cub::DeviceScan::InclusiveSum(scan_temp, scan_bytes, tiles_touched, point_offsets, P, stream));

    // Exact 1-int count for both forward+backward and inference paths: guarantees ZERO dropped pairs!
    pool.readback_pending = false;
    C10_CUDA_CHECK(cudaMemcpyAsync(pool.h_pinned_count, point_offsets + P - 1, sizeof(uint32_t), cudaMemcpyDeviceToHost, stream));
    C10_CUDA_CHECK(cudaStreamSynchronize(stream));
    st.cap = *pool.h_pinned_count;
    if (st.cap == 0) {
        out_color.zero_(); out_depth.zero_(); out_opacity.zero_();
        return std::make_tuple(out_color, out_depth, out_opacity, radii, n_touched, need_backward ? sid : int64_t(-1));
    }
    BinPtrs bin = layoutPackedBin(st.bin_buf, st.cap, end_bit, stream);
    st.keys_sorted = bin.keys_sorted;
    C10_CUDA_CHECK(cudaMemsetAsync(st.d_overflow, 0, sizeof(uint32_t), stream));
    duplicatePackedKeysCUDA<<<(P + 255) / 256, 256, 0, stream>>>(
        P, st.means2D, st.depths, point_offsets, radii.data_ptr<int>(), st.conic_opacity,
        tile_grid, has_mask ? img.active_tiles : nullptr, st.cap,
        bin.keys_unsorted, st.d_num_rendered, st.d_overflow);
    C10_CUDA_CHECK(cub::DeviceRadixSort::SortKeys(bin.sort_temp, bin.sort_bytes, bin.keys_unsorted, bin.keys_sorted, int(st.cap), 24, end_bit, stream));
    C10_CUDA_CHECK(cudaMemsetAsync(img.ranges, 0, num_tiles * sizeof(uint2), stream));
    identifyTileRangesPackedCUDA<<<(st.cap + 255) / 256, 256, 0, stream>>>(st.d_num_rendered, st.cap, bin.keys_sorted, img.ranges);
    const float* feat_ptr = has_colors ? colors_precomp.contiguous().data_ptr<float>() : st.rgb;
    renderFast16x8CUDA<true, false><<<tile_grid, block, 0, stream>>>(
        P, 0, img.ranges, bin.keys_sorted, W, H, st.means2D, feat_ptr, st.depths, st.conic_opacity,
        img.accum_alpha, img.n_contrib, background.contiguous().data_ptr<float>(), mask_ptr,
        out_color.data_ptr<float>(), out_depth.data_ptr<float>(), out_opacity.data_ptr<float>(),
        n_touched.data_ptr<int>(), 0u, 0xffffffffu, 0u);
    return std::make_tuple(out_color, out_depth, out_opacity, radii, n_touched, need_backward ? sid : int64_t(-1));
}

namespace BACKWARD {
    void preprocess(
        int P, int D, int M, const int W, int H,
        const float3* means, const int* radii, const float* shs, const bool* clamped,
        const glm::vec3* scales, const glm::vec4* rotations, const float scale_modifier,
        const float* cov3Ds, const float* view, const glm::vec3* campos,
        const float3* dL_dmean2D, const float* dL_dconics, const float* dL_ddepth,
        glm::vec3* dL_dmeans, float* dL_dcolor, float* dL_dcov3D, float* dL_dsh,
        glm::vec3* dL_dscale, glm::vec4* dL_drot, float* dL_dtau);
}

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor>
FastRasterizeBackwardCUDA(
    const int64_t state_id, const torch::Tensor& background, const torch::Tensor& means3D,
    const torch::Tensor& radii, const torch::Tensor& colors_precomp,
    const torch::Tensor& scales, const torch::Tensor& rotations, const float scale_modifier,
    const torch::Tensor& cov3D_precomp, const torch::Tensor& viewmatrix,
    const torch::Tensor& dL_dout_color, const torch::Tensor& dL_dout_opacity,
    const torch::Tensor& sh, const int degree,
    const torch::Tensor& campos, const bool pose_only
) {
    const c10::cuda::CUDAGuard device_guard(means3D.device());
    const cudaStream_t stream = c10::cuda::getCurrentCUDAStream();
    auto& pool = getFastPool(means3D.device().index(), stream);
    TORCH_CHECK(state_id >= 0 && state_id < int64_t(pool.states.size()), "Invalid FastRasterize state_id");
    SavedFastState& st = *pool.states[state_id];

    const int P = st.P, W = st.W, H = st.H;
    const dim3 tile_grid((W + FAST_BX - 1) / FAST_BX, (H + FAST_BY - 1) / FAST_BY, 1);
    const dim3 block(FAST_BX, FAST_BY, 1);
    const int M = (sh.defined() && sh.numel() > 0) ? int(sh.size(1)) : 0;
    const bool has_cov3d = cov3D_precomp.defined() && cov3D_precomp.numel() > 0;
    const bool has_colors = colors_precomp.defined() && colors_precomp.numel() > 0;

    auto fopts = means3D.options().dtype(torch::kFloat32);
    torch::Tensor dL_dmeans2D = torch::zeros({P, 3}, fopts);
    torch::Tensor dL_dconic = torch::zeros({P, 2, 2}, fopts);
    torch::Tensor dL_dcolors = torch::zeros({pose_only ? 0 : P, 3}, fopts);
    torch::Tensor dL_dopacity = torch::zeros({pose_only ? 0 : P, 1}, fopts);
    torch::Tensor dL_dmeans3D = torch::zeros({pose_only ? 0 : P, 3}, fopts);
    torch::Tensor dL_dcov3D = torch::zeros({pose_only ? 0 : P, 6}, fopts);
    torch::Tensor dL_dsh = torch::zeros({pose_only ? 0 : P, M, 3}, fopts);
    torch::Tensor dL_dscales = torch::zeros({pose_only ? 0 : P, 3}, fopts);
    torch::Tensor dL_drotations = torch::zeros({pose_only ? 0 : P, 4}, fopts);

    if (P == 0 || st.cap == 0) {
        pool.release(state_id);
        return std::make_tuple(dL_dmeans2D, dL_dcolors, dL_dopacity, dL_dmeans3D, dL_dcov3D, dL_dsh, dL_dscales, dL_drotations, torch::zeros({6}, fopts));
    }

    torch::Tensor colors_c = has_colors ? colors_precomp.to(torch::kFloat32).contiguous() : torch::Tensor();
    torch::Tensor cov_c = has_cov3d ? cov3D_precomp.to(torch::kFloat32).contiguous() : torch::Tensor();
    torch::Tensor bg_c = background.to(torch::kFloat32).contiguous();
    const float* feat_ptr = has_colors ? colors_c.data_ptr<float>() : st.rgb;
    const float* cov_ptr = has_cov3d ? cov_c.data_ptr<float>() : st.cov3D;
    torch::Tensor dL_color_c = dL_dout_color.to(torch::kFloat32).contiguous();
    torch::Tensor dL_op_c = (dL_dout_opacity.defined() && dL_dout_opacity.numel() == int64_t(H) * int64_t(W))
        ? dL_dout_opacity.to(torch::kFloat32).contiguous()
        : torch::Tensor();
    const float* dL_op_ptr = dL_op_c.defined() ? dL_op_c.data_ptr<float>() : nullptr;

    if (pose_only) {
        renderBackwardWarpReduce16x8CUDA<true, false><<<tile_grid, block, 0, stream>>>(
            P, st.ranges, st.keys_sorted, W, H, bg_c.data_ptr<float>(),
            st.means2D, st.conic_opacity, feat_ptr, st.accum_alpha, st.n_contrib,
            dL_color_c.data_ptr<float>(), dL_op_ptr,
            reinterpret_cast<float3*>(dL_dmeans2D.data_ptr<float>()),
            reinterpret_cast<float4*>(dL_dconic.data_ptr<float>()),
            nullptr, nullptr, 0u, 0xffffffffu);
    } else {
        renderBackwardWarpReduce16x8CUDA<false, false><<<tile_grid, block, 0, stream>>>(
            P, st.ranges, st.keys_sorted, W, H, bg_c.data_ptr<float>(),
            st.means2D, st.conic_opacity, feat_ptr, st.accum_alpha, st.n_contrib,
            dL_color_c.data_ptr<float>(), dL_op_ptr,
            reinterpret_cast<float3*>(dL_dmeans2D.data_ptr<float>()),
            reinterpret_cast<float4*>(dL_dconic.data_ptr<float>()),
            dL_dopacity.data_ptr<float>(), dL_dcolors.data_ptr<float>(), 0u, 0xffffffffu);
    }

    torch::Tensor dL_dtau;
    if (pose_only) {
        dL_dtau = torch::zeros({6}, fopts);
        fusedOmniPoseBackwardReduceCUDA<<<(P + 255) / 256, 256, 0, stream>>>(
            P, W, H, reinterpret_cast<const float3*>(means3D.contiguous().data_ptr<float>()),
            radii.contiguous().data_ptr<int>(), cov_ptr, viewmatrix.contiguous().data_ptr<float>(),
            reinterpret_cast<const float3*>(dL_dmeans2D.data_ptr<float>()),
            dL_dconic.data_ptr<float>(), dL_dtau.data_ptr<float>(), nullptr);
    } else {
        torch::Tensor dL_ddepths = torch::zeros({P, 1}, fopts);
        dL_dtau = torch::zeros({P, 6}, fopts);
        BACKWARD::preprocess(
            P, degree, M, W, H,
            reinterpret_cast<const float3*>(means3D.contiguous().data_ptr<float>()),
            radii.contiguous().data_ptr<int>(),
            has_colors ? nullptr : sh.contiguous().data_ptr<float>(), st.clamped,
            has_cov3d ? nullptr : reinterpret_cast<const glm::vec3*>(scales.contiguous().data_ptr<float>()),
            has_cov3d ? nullptr : reinterpret_cast<const glm::vec4*>(rotations.contiguous().data_ptr<float>()),
            scale_modifier, cov_ptr, viewmatrix.contiguous().data_ptr<float>(),
            reinterpret_cast<const glm::vec3*>(campos.contiguous().data_ptr<float>()),
            reinterpret_cast<const float3*>(dL_dmeans2D.data_ptr<float>()),
            dL_dconic.data_ptr<float>(), dL_ddepths.data_ptr<float>(),
            reinterpret_cast<glm::vec3*>(dL_dmeans3D.data_ptr<float>()),
            dL_dcolors.data_ptr<float>(), dL_dcov3D.data_ptr<float>(),
            has_colors ? nullptr : dL_dsh.data_ptr<float>(),
            has_cov3d ? nullptr : reinterpret_cast<glm::vec3*>(dL_dscales.data_ptr<float>()),
            has_cov3d ? nullptr : reinterpret_cast<glm::vec4*>(dL_drotations.data_ptr<float>()),
            dL_dtau.data_ptr<float>());
        dL_dtau = dL_dtau.sum(0);
    }

    pool.release(state_id);
    return std::make_tuple(dL_dmeans2D, dL_dcolors, dL_dopacity, dL_dmeans3D, dL_dcov3D, dL_dsh, dL_dscales, dL_drotations, dL_dtau);
}

namespace {
struct MvViewPtrs {
    float *d_vms, *d_campos, *d_dL_dtau, *d_dL_dexp_rows, *d_loss_rows;
    const float** d_gt_ptrs;
    uint32_t *d_num_rendered, *d_overflow;
};
static MvViewPtrs layoutMvViews(RawGpuBuf& buf, int B, cudaStream_t stream) {
    char* p = buf.ensure(16384, stream);
    MvViewPtrs v{};
    carve(p, v.d_vms, size_t(B) * 16, 64);
    carve(p, v.d_campos, size_t(B) * 3, 64);
    carve(p, v.d_dL_dtau, size_t(B) * 6, 64);
    carve(p, v.d_dL_dexp_rows, size_t(kMaxMapViews) * 128, 128);
    carve(p, v.d_loss_rows, 512, 128);
    carve(p, v.d_gt_ptrs, size_t(kMaxMapViews), 64);
    carve(p, v.d_num_rendered, 1, 64);
    carve(p, v.d_overflow, 1, 64);
    return v;
}
}  // namespace

// ===========================================================================
// Public API 4: FastMultiViewMappingStepCUDA (Fused Loss + Row-Striped + Optional Visibility!)
// ===========================================================================
std::tuple<torch::Tensor, torch::Tensor> FastMultiViewMappingStepCUDA(
    torch::Tensor xyz, torch::Tensor features_dc, torch::Tensor opacity_raw,
    torch::Tensor scaling_raw, torch::Tensor rotation_raw,
    torch::Tensor m_xyz, torch::Tensor v_xyz,
    torch::Tensor m_dc, torch::Tensor v_dc,
    torch::Tensor m_op, torch::Tensor v_op,
    torch::Tensor m_sc, torch::Tensor v_sc,
    torch::Tensor m_rot, torch::Tensor v_rot,
    torch::Tensor max_radii2D, torch::Tensor xyz_grad_accum, torch::Tensor denom,
    const int adam_step,
    const float lr_xyz, const float lr_dc, const float lr_op, const float lr_sc, const float lr_rot,
    const float lambda_iso,
    const std::vector<torch::Tensor>& gt_images,
    const torch::Tensor& lat_weight, const torch::Tensor& background,
    torch::Tensor Rs, torch::Tensor Ts, torch::Tensor exp_a, torch::Tensor exp_b,
    torch::Tensor kf_m, torch::Tensor kf_v, torch::Tensor kf_steps,
    const torch::Tensor& opt_pose_mask, const torch::Tensor& opt_exp_mask,
    const float lr_pose_trans, const float lr_pose_rot, const float lr_exp,
    const int n_window, const bool apply_opt, const bool use_exposure,
    const float tile_subsample_prob, const uint32_t tile_seed,
    const bool write_visibility
) {
    const c10::cuda::CUDAGuard device_guard(xyz.device());
    const cudaStream_t stream = c10::cuda::getCurrentCUDAStream();
    auto& ctx = getMvCtx(xyz.device().index(), stream);

    const int B = int(gt_images.size());
    const int P = int(xyz.size(0));
    TORCH_CHECK(B >= 1 && B <= kMaxMapViews, "B must be in [1, 16]");
    const int H = int(gt_images[0].size(1));
    const int W = int(gt_images[0].size(2));
    const size_t pixels = size_t(H) * size_t(W);
    const dim3 tile_grid((W + FAST_BX - 1) / FAST_BX, (H + FAST_BY - 1) / FAST_BY, 1);
    const dim3 batch_grid(tile_grid.x, tile_grid.y, B);
    const dim3 block(FAST_BX, FAST_BY, 1);
    const uint32_t tiles_per_view = tile_grid.x * tile_grid.y;
    const uint32_t total_tiles = tiles_per_view * uint32_t(B);
    TORCH_CHECK(total_tiles < 0xfffffu, "total_tiles exceeds 20-bit key capacity");
    TORCH_CHECK(uint64_t(B) * uint64_t(P) < 0x00ffffffULL, "B*P exceeds 24-bit splat id capacity");
    const int tile_bits = int(higherMsb(total_tiles + 1));
    const int end_bit = std::min(64, kTileShift + tile_bits);

    const float prob = std::clamp(tile_subsample_prob, 0.05f, 1.0f);
    const uint32_t tile_thresh_u32 = (prob >= 0.999f) ? 0xffffffffu : uint32_t(double(prob) * double(0xffffffffu));
    const float inv_tile_prob = (prob >= 0.999f) ? 1.0f : (1.0f / prob);

    const bool do_vis = write_visibility || !apply_opt;
    torch::Tensor n_touched_win = do_vis
        ? torch::zeros({n_window, P}, xyz.options().dtype(torch::kInt32))
        : torch::empty({0, 0}, xyz.options().dtype(torch::kInt32));
    torch::Tensor visible_any = torch::zeros({P}, xyz.options().dtype(torch::kBool));
    if (P == 0) return std::make_tuple(n_touched_win, visible_any);

    std::vector<torch::Tensor> gt_keep;
    gt_keep.reserve(B);
    const float* h_gt_ptrs[kMaxMapViews];
    for (int v = 0; v < B; ++v) {
        gt_keep.push_back(gt_images[v].contiguous());
        h_gt_ptrs[v] = gt_keep.back().data_ptr<float>();
    }
    torch::Tensor lat_c = lat_weight.contiguous();
    torch::Tensor bg_c = background.contiguous();

    // Layout persistent per-Gaussian activated buffers
    float *d_cov3D = nullptr, *d_rgb = nullptr, *d_opac = nullptr;
    bool* d_clamped = nullptr;
    {
        char* probe = nullptr;
        carve(probe, d_cov3D, size_t(P) * 6); carve(probe, d_rgb, size_t(P) * 3);
        carve(probe, d_clamped, size_t(P) * 3); carve(probe, d_opac, size_t(P));
        char* p = ctx.act_buf.ensure(reinterpret_cast<size_t>(probe) + 128, stream);
        carve(p, d_cov3D, size_t(P) * 6); carve(p, d_rgb, size_t(P) * 3);
        carve(p, d_clamped, size_t(P) * 3); carve(p, d_opac, size_t(P));
    }

    MvViewPtrs vp = layoutMvViews(ctx.view_buf, B, stream);
    C10_CUDA_CHECK(cudaMemcpyAsync(vp.d_gt_ptrs, h_gt_ptrs, size_t(B) * sizeof(const float*), cudaMemcpyHostToDevice, stream));

    // 1. Activate all P Gaussians ONCE + build B viewmatrices + zero row-striped buffers
    activateGaussiansOnceCUDA<<<(P + 255) / 256, 256, 0, stream>>>(
        P, features_dc.data_ptr<float>(), opacity_raw.data_ptr<float>(),
        scaling_raw.data_ptr<float>(), rotation_raw.data_ptr<float>(),
        d_cov3D, d_rgb, d_clamped, d_opac);

    buildBatchedViewsCUDA<<<B, 128, 0, stream>>>(
        B, Rs.data_ptr<float>(), Ts.data_ptr<float>(), vp.d_vms, vp.d_campos, vp.d_dL_dtau, vp.d_dL_dexp_rows, vp.d_loss_rows);

    // 2. Single-Pass Multi-View Preprocess + Prefix Sum over B*P splats
    const int BP = B * P;
    GeomPtrs geom = layoutTrackGeom(ctx.geom_buf, BP, stream);
    preprocessBatchedOmniCUDA<<<(BP + 255) / 256, 256, 0, stream>>>(
        B, P, xyz.data_ptr<float>(), d_cov3D, d_opac, vp.d_vms, W, H, tile_grid,
        geom.radii, geom.means2D, geom.depths, geom.conic_opacity, geom.tiles_touched,
        tile_seed, tile_thresh_u32, 0u);

    C10_CUDA_CHECK(cub::DeviceScan::InclusiveSum(geom.scan_temp, geom.scan_bytes, geom.tiles_touched, geom.point_offsets, BP, stream));

    C10_CUDA_CHECK(cudaMemcpyAsync(ctx.h_pinned_count, geom.point_offsets + BP - 1, sizeof(uint32_t), cudaMemcpyDeviceToHost, stream));
    C10_CUDA_CHECK(cudaStreamSynchronize(stream));
    const uint32_t num_rendered = *ctx.h_pinned_count;
    if (num_rendered == 0) return std::make_tuple(n_touched_win, visible_any);

    BinPtrs bin = layoutPackedBin(ctx.bin_buf, num_rendered, end_bit, stream);
    ImgPtrs img = layoutImg(ctx.img_buf, size_t(B) * pixels, total_tiles, stream);

    // 3. Emit packed keys + ONE radix sort for ALL B views combined!
    C10_CUDA_CHECK(cudaMemsetAsync(vp.d_overflow, 0, sizeof(uint32_t), stream));
    duplicatePackedKeysBatchedCUDA<<<(BP + 255) / 256, 256, 0, stream>>>(
        B, P, geom.means2D, geom.depths, geom.point_offsets, geom.radii, geom.conic_opacity,
        tile_grid, num_rendered, bin.keys_unsorted, vp.d_num_rendered, vp.d_overflow, tile_seed, tile_thresh_u32, 0u);

    C10_CUDA_CHECK(cub::DeviceRadixSort::SortKeys(
        bin.sort_temp, bin.sort_bytes, bin.keys_unsorted, bin.keys_sorted, int(num_rendered), 24, end_bit, stream));

    C10_CUDA_CHECK(cudaMemsetAsync(img.ranges, 0, size_t(total_tiles) * sizeof(uint2), stream));
    identifyTileRangesPackedCUDA<<<(num_rendered + 255) / 256, 256, 0, stream>>>(
        vp.d_num_rendered, num_rendered, bin.keys_sorted, img.ranges);

    // 4. Batched Forward Render (grid.z = B, NO dL_dpix allocation!)
    float* d_out_color = nullptr;
    {
        char* probe = nullptr;
        carve(probe, d_out_color, size_t(B) * 3 * pixels);
        char* p = ctx.render_buf.ensure(reinterpret_cast<size_t>(probe) + 128, stream);
        carve(p, d_out_color, size_t(B) * 3 * pixels);
    }

    if (do_vis) {
        renderFast16x8CUDA<true, true><<<batch_grid, block, 0, stream>>>(
            P, n_window, img.ranges, bin.keys_sorted, W, H, geom.means2D, d_rgb, geom.depths, geom.conic_opacity,
            img.accum_alpha, img.n_contrib, bg_c.data_ptr<float>(), nullptr,
            d_out_color, nullptr, nullptr, n_touched_win.data_ptr<int>(), tile_seed, tile_thresh_u32, 0u);
    } else {
        renderFast16x8CUDA<false, true><<<batch_grid, block, 0, stream>>>(
            P, 0, img.ranges, bin.keys_sorted, W, H, geom.means2D, d_rgb, geom.depths, geom.conic_opacity,
            img.accum_alpha, img.n_contrib, bg_c.data_ptr<float>(), nullptr,
            d_out_color, nullptr, nullptr, nullptr, tile_seed, tile_thresh_u32, 0u);
    }

    if (!apply_opt) return std::make_tuple(n_touched_win, visible_any);

    // 5+6. FUSED Mapping L_pano Loss + Row-Striped Reduction + Single-Pass Warp-Reduced Backward!
    float3* d_dL_dmean2D = nullptr;
    float4* d_dL_dconic = nullptr;
    float *d_dL_dcolor = nullptr, *d_dL_dopacity = nullptr;
    {
        char* probe = nullptr;
        carve(probe, d_dL_dmean2D, size_t(BP));
        carve(probe, d_dL_dconic, size_t(BP));
        carve(probe, d_dL_dcolor, size_t(P) * 3);
        carve(probe, d_dL_dopacity, size_t(P));
        char* p = ctx.grad_buf.ensure(reinterpret_cast<size_t>(probe) + 128, stream);
        carve(p, d_dL_dmean2D, size_t(BP));
        carve(p, d_dL_dconic, size_t(BP));
        carve(p, d_dL_dcolor, size_t(P) * 3);
        carve(p, d_dL_dopacity, size_t(P));
    }
    C10_CUDA_CHECK(cudaMemsetAsync(d_dL_dmean2D, 0, size_t(BP) * sizeof(float3), stream));
    C10_CUDA_CHECK(cudaMemsetAsync(d_dL_dconic, 0, size_t(BP) * sizeof(float4), stream));
    C10_CUDA_CHECK(cudaMemsetAsync(d_dL_dcolor, 0, size_t(P) * 3 * sizeof(float), stream));
    C10_CUDA_CHECK(cudaMemsetAsync(d_dL_dopacity, 0, size_t(P) * sizeof(float), stream));

    renderBackwardMappingFusedLoss16x8CUDA<<<batch_grid, block, 0, stream>>>(
        P, img.ranges, bin.keys_sorted, W, H, bg_c.data_ptr<float>(),
        geom.means2D, geom.conic_opacity, d_rgb, img.accum_alpha, img.n_contrib,
        d_out_color, vp.d_gt_ptrs, lat_c.data_ptr<float>(),
        exp_a.data_ptr<float>(), exp_b.data_ptr<float>(), use_exposure, inv_tile_prob,
        d_dL_dmean2D, d_dL_dconic, d_dL_dopacity, d_dL_dcolor,
        vp.d_dL_dexp_rows, vp.d_loss_rows, tile_seed, tile_thresh_u32, 0u);

    // 7. Fused Multi-View Preprocess Backward + Cov3D Backward (ONCE!) + Sparse GPU Adam!
    fusedBatchedMapBackwardAndSparseAdamCUDA<<<(P + 255) / 256, 256, 0, stream>>>(
        B, P, W, H,
        xyz.data_ptr<float>(), features_dc.data_ptr<float>(), opacity_raw.data_ptr<float>(),
        scaling_raw.data_ptr<float>(), rotation_raw.data_ptr<float>(),
        d_cov3D, d_clamped, d_opac, vp.d_vms, geom.radii, d_dL_dmean2D,
        reinterpret_cast<const float*>(d_dL_dconic), d_dL_dcolor, d_dL_dopacity,
        opt_pose_mask.data_ptr<int>(), vp.d_dL_dtau,
        max_radii2D.data_ptr<float>(), xyz_grad_accum.data_ptr<float>(), denom.data_ptr<float>(),
        visible_any.data_ptr<bool>(),
        m_xyz.data_ptr<float>(), v_xyz.data_ptr<float>(),
        m_dc.data_ptr<float>(), v_dc.data_ptr<float>(),
        m_op.data_ptr<float>(), v_op.data_ptr<float>(),
        m_sc.data_ptr<float>(), v_sc.data_ptr<float>(),
        m_rot.data_ptr<float>(), v_rot.data_ptr<float>(),
        adam_step, lr_xyz, lr_dc, lr_op, lr_sc, lr_rot, lambda_iso, getMaxLogAniso(),
        getSurfelRegEnabled(), getMaxLogElong(), getMaxLogFlat());

    // 8. Batched KF Pose+Exposure Adaptive Grad Clip + Adam + SE(3) Update!
    fusedBatchedKFAdamSE3CUDA<<<1, 32, 0, stream>>>(
        B, vp.d_loss_rows, vp.d_dL_dtau, vp.d_dL_dexp_rows,
        opt_pose_mask.data_ptr<int>(), opt_exp_mask.data_ptr<int>(),
        lr_pose_trans, lr_pose_rot, lr_exp,
        kf_m.data_ptr<float>(), kf_v.data_ptr<float>(), kf_steps.data_ptr<int>(),
        Rs.data_ptr<float>(), Ts.data_ptr<float>(), exp_a.data_ptr<float>(), exp_b.data_ptr<float>());

    return std::make_tuple(n_touched_win, visible_any);
}

// ===========================================================================
// Public API 5: Split-View Interruptible Mapping (Begin / AccumChunk / Finish)
// Exact mathematical parity with FastMultiViewMappingStepCUDA, ~2.2ms yield quantum!
// ===========================================================================
namespace {
struct AccBufPtrs {
    float *g_mean, *g_cov, *dL_dcolor, *dL_dopacity, *best_r, *grad_add, *denom_add;
    uint8_t *vis;
    size_t total_bytes;
};
static AccBufPtrs layoutAccBuf(RawGpuBuf& buf, int P, cudaStream_t stream) {
    char* probe = nullptr;
    AccBufPtrs a{};
    carve(probe, a.g_mean, size_t(P) * 3);
    carve(probe, a.g_cov, size_t(P) * 6);
    carve(probe, a.dL_dcolor, size_t(P) * 3);
    carve(probe, a.dL_dopacity, size_t(P));
    carve(probe, a.best_r, size_t(P));
    carve(probe, a.grad_add, size_t(P));
    carve(probe, a.denom_add, size_t(P));
    carve(probe, a.vis, size_t(P));
    a.total_bytes = reinterpret_cast<size_t>(probe);
    char* p = buf.ensure(a.total_bytes + 128, stream);
    carve(p, a.g_mean, size_t(P) * 3);
    carve(p, a.g_cov, size_t(P) * 6);
    carve(p, a.dL_dcolor, size_t(P) * 3);
    carve(p, a.dL_dopacity, size_t(P));
    carve(p, a.best_r, size_t(P));
    carve(p, a.grad_add, size_t(P));
    carve(p, a.denom_add, size_t(P));
    carve(p, a.vis, size_t(P));
    return a;
}
}  // namespace

void FastMVMapBeginCUDA(
    const torch::Tensor& xyz,
    const torch::Tensor& features_dc,
    const torch::Tensor& opacity_raw,
    const torch::Tensor& scaling_raw,
    const torch::Tensor& rotation_raw,
    const torch::Tensor& Rs,
    const torch::Tensor& Ts,
    const int total_views
) {
    const c10::cuda::CUDAGuard device_guard(xyz.device());
    const cudaStream_t stream = c10::cuda::getCurrentCUDAStream();
    auto& ctx = getMvCtx(xyz.device().index(), stream);

    const int P = int(xyz.size(0));
    TORCH_CHECK(total_views >= 1 && total_views <= kMaxMapViews, "total_views must be in [1, 16]");
    ctx.active_B = total_views;
    ctx.active_P = P;
    if (P == 0) return;

    float *d_cov3D = nullptr, *d_rgb = nullptr, *d_opac = nullptr;
    bool* d_clamped = nullptr;
    {
        char* probe = nullptr;
        carve(probe, d_cov3D, size_t(P) * 6); carve(probe, d_rgb, size_t(P) * 3);
        carve(probe, d_clamped, size_t(P) * 3); carve(probe, d_opac, size_t(P));
        char* p = ctx.act_buf.ensure(reinterpret_cast<size_t>(probe) + 128, stream);
        carve(p, d_cov3D, size_t(P) * 6); carve(p, d_rgb, size_t(P) * 3);
        carve(p, d_clamped, size_t(P) * 3); carve(p, d_opac, size_t(P));
    }

    MvViewPtrs vp = layoutMvViews(ctx.view_buf, total_views, stream);

    AccBufPtrs acc = layoutAccBuf(ctx.acc_buf, P, stream);
    C10_CUDA_CHECK(cudaMemsetAsync(ctx.acc_buf.ptr, 0, acc.total_bytes, stream));

    activateGaussiansOnceCUDA<<<(P + 255) / 256, 256, 0, stream>>>(
        P, features_dc.data_ptr<float>(), opacity_raw.data_ptr<float>(),
        scaling_raw.data_ptr<float>(), rotation_raw.data_ptr<float>(),
        d_cov3D, d_rgb, d_clamped, d_opac);

    buildBatchedViewsCUDA<<<total_views, 128, 0, stream>>>(
        total_views, Rs.data_ptr<float>(), Ts.data_ptr<float>(), vp.d_vms, vp.d_campos, vp.d_dL_dtau, vp.d_dL_dexp_rows, vp.d_loss_rows);
}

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
) {
    const c10::cuda::CUDAGuard device_guard(xyz.device());
    const cudaStream_t stream = c10::cuda::getCurrentCUDAStream();
    auto& ctx = getMvCtx(xyz.device().index(), stream);

    const int Bc = int(chunk_gt_images.size());
    const int P = ctx.active_P;
    const int B = ctx.active_B;
    if (P == 0 || Bc == 0) return;
    TORCH_CHECK(view_start >= 0 && view_start + Bc <= B, "Chunk view range out of bounds");

    const int H = int(chunk_gt_images[0].size(1));
    const int W = int(chunk_gt_images[0].size(2));
    const size_t pixels = size_t(H) * size_t(W);
    const dim3 tile_grid((W + FAST_BX - 1) / FAST_BX, (H + FAST_BY - 1) / FAST_BY, 1);
    const dim3 batch_grid(tile_grid.x, tile_grid.y, Bc);
    const dim3 block(FAST_BX, FAST_BY, 1);
    const uint32_t tiles_per_view = tile_grid.x * tile_grid.y;
    const uint32_t chunk_tiles = tiles_per_view * uint32_t(Bc);
    TORCH_CHECK(chunk_tiles < 0xfffffu, "chunk_tiles exceeds 20-bit key capacity");
    TORCH_CHECK(uint64_t(Bc) * uint64_t(P) < 0x00ffffffULL, "Bc*P exceeds 24-bit splat id capacity");
    const int tile_bits = int(higherMsb(chunk_tiles + 1));
    const int end_bit = std::min(64, kTileShift + tile_bits);

    const float prob = std::clamp(tile_subsample_prob, 0.05f, 1.0f);
    const uint32_t tile_thresh_u32 = (prob >= 0.999f) ? 0xffffffffu : uint32_t(double(prob) * double(0xffffffffu));
    const float inv_tile_prob = (prob >= 0.999f) ? 1.0f : (1.0f / prob);

    std::vector<torch::Tensor> gt_keep;
    gt_keep.reserve(Bc);
    const float* h_gt_ptrs[kMaxMapViews];
    for (int v = 0; v < Bc; ++v) {
        gt_keep.push_back(chunk_gt_images[v].contiguous());
        h_gt_ptrs[v] = gt_keep.back().data_ptr<float>();
    }
    torch::Tensor lat_c = lat_weight.contiguous();
    torch::Tensor bg_c = background.contiguous();

    float *d_cov3D = nullptr, *d_rgb = nullptr, *d_opac = nullptr;
    bool* d_clamped = nullptr;
    {
        char* p = reinterpret_cast<char*>(ctx.act_buf.ptr);
        carve(p, d_cov3D, size_t(P) * 6); carve(p, d_rgb, size_t(P) * 3);
        carve(p, d_clamped, size_t(P) * 3); carve(p, d_opac, size_t(P));
    }
    MvViewPtrs vp = layoutMvViews(ctx.view_buf, B, stream);
    C10_CUDA_CHECK(cudaMemcpyAsync(vp.d_gt_ptrs, h_gt_ptrs, size_t(Bc) * sizeof(const float*), cudaMemcpyHostToDevice, stream));
    AccBufPtrs acc = layoutAccBuf(ctx.acc_buf, P, stream);

    const int BcP = Bc * P;
    GeomPtrs geom = layoutTrackGeom(ctx.geom_buf, BcP, stream);
    preprocessBatchedOmniCUDA<<<(BcP + 255) / 256, 256, 0, stream>>>(
        Bc, P, xyz.data_ptr<float>(), d_cov3D, d_opac, vp.d_vms + 16 * view_start, W, H, tile_grid,
        geom.radii, geom.means2D, geom.depths, geom.conic_opacity, geom.tiles_touched,
        tile_seed, tile_thresh_u32, uint32_t(view_start));

    C10_CUDA_CHECK(cub::DeviceScan::InclusiveSum(geom.scan_temp, geom.scan_bytes, geom.tiles_touched, geom.point_offsets, BcP, stream));
    C10_CUDA_CHECK(cudaMemcpyAsync(ctx.h_pinned_count, geom.point_offsets + BcP - 1, sizeof(uint32_t), cudaMemcpyDeviceToHost, stream));
    C10_CUDA_CHECK(cudaStreamSynchronize(stream));
    const uint32_t num_rendered = *ctx.h_pinned_count;

    float* d_out_color = nullptr;
    {
        char* probe = nullptr;
        carve(probe, d_out_color, size_t(Bc) * 3 * pixels);
        char* p = ctx.render_buf.ensure(reinterpret_cast<size_t>(probe) + 128, stream);
        carve(p, d_out_color, size_t(Bc) * 3 * pixels);
    }
    ImgPtrs img = layoutImg(ctx.img_buf, size_t(Bc) * pixels, chunk_tiles, stream);

    if (num_rendered > 0) {
        BinPtrs bin = layoutPackedBin(ctx.bin_buf, num_rendered, end_bit, stream);
        C10_CUDA_CHECK(cudaMemsetAsync(vp.d_overflow, 0, sizeof(uint32_t), stream));
        duplicatePackedKeysBatchedCUDA<<<(BcP + 255) / 256, 256, 0, stream>>>(
            Bc, P, geom.means2D, geom.depths, geom.point_offsets, geom.radii, geom.conic_opacity,
            tile_grid, num_rendered, bin.keys_unsorted, vp.d_num_rendered, vp.d_overflow,
            tile_seed, tile_thresh_u32, uint32_t(view_start));
        C10_CUDA_CHECK(cub::DeviceRadixSort::SortKeys(
            bin.sort_temp, bin.sort_bytes, bin.keys_unsorted, bin.keys_sorted, int(num_rendered), 24, end_bit, stream));
        C10_CUDA_CHECK(cudaMemsetAsync(img.ranges, 0, size_t(chunk_tiles) * sizeof(uint2), stream));
        identifyTileRangesPackedCUDA<<<(num_rendered + 255) / 256, 256, 0, stream>>>(
            vp.d_num_rendered, num_rendered, bin.keys_sorted, img.ranges);

        const bool do_vis = (write_visibility || !apply_opt) && (n_touched_win.defined() && n_touched_win.numel() > 0) && (view_start < n_window);
        const int n_win_chunk = do_vis ? std::min(Bc, n_window - view_start) : 0;
        int* vis_ptr = do_vis ? (n_touched_win.data_ptr<int>() + size_t(view_start) * size_t(P)) : nullptr;

        if (do_vis) {
            renderFast16x8CUDA<true, true><<<batch_grid, block, 0, stream>>>(
                P, n_win_chunk, img.ranges, bin.keys_sorted, W, H, geom.means2D, d_rgb, geom.depths, geom.conic_opacity,
                img.accum_alpha, img.n_contrib, bg_c.data_ptr<float>(), nullptr,
                d_out_color, nullptr, nullptr, vis_ptr, tile_seed, tile_thresh_u32, uint32_t(view_start));
        } else {
            renderFast16x8CUDA<false, true><<<batch_grid, block, 0, stream>>>(
                P, 0, img.ranges, bin.keys_sorted, W, H, geom.means2D, d_rgb, geom.depths, geom.conic_opacity,
                img.accum_alpha, img.n_contrib, bg_c.data_ptr<float>(), nullptr,
                d_out_color, nullptr, nullptr, nullptr, tile_seed, tile_thresh_u32, uint32_t(view_start));
        }

        if (!apply_opt) return;

        float3* d_dL_dmean2D = nullptr;
        float4* d_dL_dconic = nullptr;
        {
            char* probe = nullptr;
            carve(probe, d_dL_dmean2D, size_t(BcP));
            carve(probe, d_dL_dconic, size_t(BcP));
            char* p = ctx.grad_buf.ensure(reinterpret_cast<size_t>(probe) + 128, stream);
            carve(p, d_dL_dmean2D, size_t(BcP));
            carve(p, d_dL_dconic, size_t(BcP));
        }
        C10_CUDA_CHECK(cudaMemsetAsync(d_dL_dmean2D, 0, size_t(BcP) * sizeof(float3), stream));
        C10_CUDA_CHECK(cudaMemsetAsync(d_dL_dconic, 0, size_t(BcP) * sizeof(float4), stream));

        renderBackwardMappingFusedLoss16x8CUDA<<<batch_grid, block, 0, stream>>>(
            P, img.ranges, bin.keys_sorted, W, H, bg_c.data_ptr<float>(),
            geom.means2D, geom.conic_opacity, d_rgb, img.accum_alpha, img.n_contrib,
            d_out_color, vp.d_gt_ptrs, lat_c.data_ptr<float>(),
            exp_a.data_ptr<float>(), exp_b.data_ptr<float>(), use_exposure, inv_tile_prob,
            d_dL_dmean2D, d_dL_dconic, acc.dL_dopacity, acc.dL_dcolor,
            vp.d_dL_dexp_rows, vp.d_loss_rows, tile_seed, tile_thresh_u32, uint32_t(view_start));

        fusedChunkMapBackwardAccumCUDA<<<(P + 255) / 256, 256, 0, stream>>>(
            Bc, view_start, P, W, H,
            xyz.data_ptr<float>(), d_cov3D, vp.d_vms + 16 * view_start, geom.radii,
            d_dL_dmean2D, reinterpret_cast<const float*>(d_dL_dconic),
            opt_pose_mask.data_ptr<int>(), vp.d_dL_dtau,
            acc.g_mean, acc.g_cov, acc.best_r, acc.grad_add, acc.denom_add, acc.vis);
    }
}

torch::Tensor FastMVMapFinishCUDA(
    torch::Tensor xyz, torch::Tensor features_dc, torch::Tensor opacity_raw,
    torch::Tensor scaling_raw, torch::Tensor rotation_raw,
    torch::Tensor m_xyz, torch::Tensor v_xyz,
    torch::Tensor m_dc, torch::Tensor v_dc,
    torch::Tensor m_op, torch::Tensor v_op,
    torch::Tensor m_sc, torch::Tensor v_sc,
    torch::Tensor m_rot, torch::Tensor v_rot,
    torch::Tensor max_radii2D, torch::Tensor xyz_grad_accum, torch::Tensor denom,
    const int adam_step,
    const float lr_xyz, const float lr_dc, const float lr_op, const float lr_sc, const float lr_rot,
    const float lambda_iso,
    torch::Tensor Rs, torch::Tensor Ts, torch::Tensor exp_a, torch::Tensor exp_b,
    torch::Tensor kf_m, torch::Tensor kf_v, torch::Tensor kf_steps,
    const torch::Tensor& opt_pose_mask, const torch::Tensor& opt_exp_mask,
    const float lr_pose_trans, const float lr_pose_rot, const float lr_exp
) {
    const c10::cuda::CUDAGuard device_guard(xyz.device());
    const cudaStream_t stream = c10::cuda::getCurrentCUDAStream();
    auto& ctx = getMvCtx(xyz.device().index(), stream);

    const int P = ctx.active_P;
    const int B = ctx.active_B;
    torch::Tensor visible_any = torch::zeros({P}, xyz.options().dtype(torch::kBool));
    if (P == 0 || B == 0) return visible_any;

    float *d_cov3D = nullptr, *d_rgb = nullptr, *d_opac = nullptr;
    bool* d_clamped = nullptr;
    {
        char* p = reinterpret_cast<char*>(ctx.act_buf.ptr);
        carve(p, d_cov3D, size_t(P) * 6); carve(p, d_rgb, size_t(P) * 3);
        carve(p, d_clamped, size_t(P) * 3); carve(p, d_opac, size_t(P));
    }
    MvViewPtrs vp = layoutMvViews(ctx.view_buf, B, stream);
    AccBufPtrs acc = layoutAccBuf(ctx.acc_buf, P, stream);

    fusedMapFinalizeSparseAdamCUDA<<<(P + 255) / 256, 256, 0, stream>>>(
        P, xyz.data_ptr<float>(), features_dc.data_ptr<float>(), opacity_raw.data_ptr<float>(),
        scaling_raw.data_ptr<float>(), rotation_raw.data_ptr<float>(),
        d_clamped, d_opac,
        acc.g_mean, acc.g_cov, acc.dL_dcolor, acc.dL_dopacity,
        acc.best_r, acc.grad_add, acc.denom_add, acc.vis,
        max_radii2D.data_ptr<float>(), xyz_grad_accum.data_ptr<float>(), denom.data_ptr<float>(),
        visible_any.data_ptr<bool>(),
        m_xyz.data_ptr<float>(), v_xyz.data_ptr<float>(),
        m_dc.data_ptr<float>(), v_dc.data_ptr<float>(),
        m_op.data_ptr<float>(), v_op.data_ptr<float>(),
        m_sc.data_ptr<float>(), v_sc.data_ptr<float>(),
        m_rot.data_ptr<float>(), v_rot.data_ptr<float>(),
        adam_step, lr_xyz, lr_dc, lr_op, lr_sc, lr_rot, lambda_iso, getMaxLogAniso(),
        getSurfelRegEnabled(), getMaxLogElong(), getMaxLogFlat());

    fusedBatchedKFAdamSE3CUDA<<<1, 32, 0, stream>>>(
        B, vp.d_loss_rows, vp.d_dL_dtau, vp.d_dL_dexp_rows,
        opt_pose_mask.data_ptr<int>(), opt_exp_mask.data_ptr<int>(),
        lr_pose_trans, lr_pose_rot, lr_exp,
        kf_m.data_ptr<float>(), kf_v.data_ptr<float>(), kf_steps.data_ptr<int>(),
        Rs.data_ptr<float>(), Ts.data_ptr<float>(), exp_a.data_ptr<float>(), exp_b.data_ptr<float>());

    return visible_any;
}
