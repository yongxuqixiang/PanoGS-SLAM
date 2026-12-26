#pragma once

#include "auxiliary.h"

namespace erp_replay
{
constexpr unsigned kWarpSize = 32;
constexpr unsigned kFullWarp = 0xffffffffu;
static_assert(NUM_CHANNELS == 3 && BLOCK_X * BLOCK_Y == 256);

// Reuse the released shader's tests and gradient convention at the alpha clamp.
__device__ __forceinline__ float sample_alpha(float2 mean, float4 conic, int x, int y,
                                                float2& offset, float& gaussian)
{
    offset = make_float2(mean.x - float(x), mean.y - float(y));
    const float power = -0.5f * (conic.x * offset.x * offset.x + conic.z * offset.y * offset.y)
                        - conic.y * offset.x * offset.y;
    if (power > 0.0f)
        return 0.0f;
    gaussian = exp(power);
    return min(0.99f, conic.w * gaussian);
}

__device__ __forceinline__ float dot_rgb(float3 a, float3 b)
{
    return a.x * b.x + a.y * b.y + a.z * b.z;
}

__device__ __forceinline__ float3 rgb_gradient(const float* gradient, int stride, int pixel)
{
    return make_float3(gradient[pixel], gradient[stride + pixel], gradient[2 * stride + pixel]);
}

__device__ __forceinline__ unsigned first_slot(uint2 range, unsigned tile)
{
    // Each tile receives at least ceil(range length / 32) slots without a second scan.
    return range.x / kWarpSize + tile;
}

__global__ void checkpoint_pixels(
    const uint2* ranges, const uint32_t* point_list, int width, int height,
    const float* background, const float2* means, const float4* conics, const float* colors,
    const float* final_t, const uint32_t* last_contributors, const float* pixel_gradients,
    unsigned first, unsigned end_slot, unsigned* slot_to_tile, float2* checkpoints)
{
    constexpr int pixels = BLOCK_X * BLOCK_Y;
    const unsigned thread = threadIdx.y * BLOCK_X + threadIdx.x;
    const unsigned tile = blockIdx.y * gridDim.x + blockIdx.x;
    const uint2 range = ranges[tile];
    const int x = blockIdx.x * BLOCK_X + threadIdx.x;
    const int y = blockIdx.y * BLOCK_Y + threadIdx.y;
    const int pixel = y * width + x;
    const bool inside = x < width && y < height;
    const int last = inside ? last_contributors[pixel] : 0;

    __shared__ unsigned warp_max[pixels / kWarpSize];
    const unsigned local_max = warpMaximum(unsigned(last));
    if ((thread & 31) == 0)
        warp_max[thread / kWarpSize] = local_max;
    __syncthreads();
    unsigned maximum = 0;
    #pragma unroll
    for (unsigned entry : warp_max)
        maximum = max(maximum, entry);
    if (!maximum)
        return;
    const unsigned start = first_slot(range, tile);
    const int buckets = (maximum + kWarpSize - 1) / kWarpSize;
    if (start >= end_slot || start + buckets <= first)
        return;
    const int first_bucket = int(max(first, start) - start);
    const int last_bucket = int(min(end_slot, start + buckets) - start);
    for (int bucket = first_bucket + thread; bucket < last_bucket; bucket += pixels)
        slot_to_tile[start + bucket - first] = tile;

    const float3 loss = inside ? rgb_gradient(pixel_gradients, width * height, pixel) : make_float3(0, 0, 0);
    const float3 bg = make_float3(background[0], background[1], background[2]);
    float t = inside ? final_t[pixel] : 0.0f;
    float remaining = dot_rgb(bg, loss);
    __shared__ float2 centers[pixels];
    __shared__ float4 conic_batch[pixels];
    __shared__ float3 color_batch[pixels];

    for (int end = buckets * kWarpSize; end > first_bucket * int(kWarpSize); end -= pixels)
    {
        const int index = end - 1 - thread;
        if (index >= 0 && index < int(maximum))
        {
            const unsigned gaussian = point_list[range.x + index];
            centers[thread] = means[gaussian];
            conic_batch[thread] = conics[gaussian];
            color_batch[thread] = make_float3(colors[3 * gaussian], colors[3 * gaussian + 1],
                                               colors[3 * gaussian + 2]);
        }
        __syncthreads();
        if (inside)
        {
            for (int offset = 0; offset < min(end - first_bucket * int(kWarpSize), pixels); ++offset)
            {
                const int item = end - 1 - offset;
                if ((offset & 31) == 0 && item / int(kWarpSize) < last_bucket
                    && item + 1 - int(kWarpSize) < last)
                    checkpoints[(start + item / kWarpSize - first) * size_t(pixels) + thread] =
                        make_float2(t, remaining);
                if (item >= last || item < (first_bucket + 1) * int(kWarpSize))
                    continue;
                float2 displacement;
                float gaussian;
                const float alpha = sample_alpha(centers[offset], conic_batch[offset], x, y, displacement, gaussian);
                if (alpha >= 1.0f / 255.0f)
                {
                    const float one_minus_alpha = 1.0f - alpha;
                    t /= one_minus_alpha;
                    remaining = alpha * dot_rgb(color_batch[offset], loss) + one_minus_alpha * remaining;
                }
            }
        }
        __syncthreads();
    }
}

__global__ void propagate_splats(
    unsigned first, unsigned slots, const unsigned* slot_to_tile, const float2* checkpoints,
    const uint2* ranges, const uint32_t* point_list, int width, int height,
    const float2* means, const float4* conics, const float* colors,
    const uint32_t* last_contributors, const float* pixel_gradients,
    float3* mean_grad, float4* conic_grad, float* opacity_grad, float* color_grad)
{
    constexpr int pixels = BLOCK_X * BLOCK_Y;
    const unsigned thread = blockIdx.x * blockDim.x + threadIdx.x;
    const unsigned slot = thread / kWarpSize;
    const unsigned lane = threadIdx.x & 31;
    if (slot >= slots)
        return;
    const unsigned tile = slot_to_tile[slot];
    if (tile == ~0u)
        return;
    const uint2 range = ranges[tile];
    const int bucket = first + slot - first_slot(range, tile);
    const int splat = (bucket + 1) * kWarpSize - 1 - lane;
    const bool valid = splat < int(range.y - range.x);
    unsigned gaussian_id = 0;
    float2 mean = {};
    float4 conic = {};
    float3 color = {};
    if (valid)
    {
        gaussian_id = point_list[range.x + splat];
        mean = means[gaussian_id];
        conic = conics[gaussian_id];
        color = make_float3(colors[3 * gaussian_id], colors[3 * gaussian_id + 1],
                            colors[3 * gaussian_id + 2]);
    }

    const int grid_width = (width + BLOCK_X - 1) / BLOCK_X;
    const int tile_x = (tile % grid_width) * BLOCK_X;
    const int tile_y = (tile / grid_width) * BLOCK_Y;
    const float2* states = checkpoints + size_t(slot) * pixels;

    float t = 0.0f;
    float remaining = 0.0f;
    float3 g_rgb = {};
    int last = 0;
    float2 dm = {};
    float3 dc = {};
    float3 dcolor = {};
    float do_p = 0.0f;
    bool any = false;

    for (int step = 0; step < pixels + kWarpSize - 1; ++step)
    {
        t = __shfl_up_sync(kFullWarp, t, 1);
        remaining = __shfl_up_sync(kFullWarp, remaining, 1);
        g_rgb.x = __shfl_up_sync(kFullWarp, g_rgb.x, 1);
        g_rgb.y = __shfl_up_sync(kFullWarp, g_rgb.y, 1);
        g_rgb.z = __shfl_up_sync(kFullWarp, g_rgb.z, 1);
        last = __shfl_up_sync(kFullWarp, last, 1);
        const int local = step - lane;
        const int x = tile_x + (local & (BLOCK_X - 1));
        const int y = tile_y + local / BLOCK_X;

        if (lane == 0)
        {
            last = 0;
            if (step < pixels && x < width && y < height)
            {
                const int pixel = y * width + x;
                last = last_contributors[pixel];
                if (int(bucket * kWarpSize) < last)
                {
                    const float2 state = states[local];
                    t = state.x;
                    remaining = state.y;
                    g_rgb = rgb_gradient(pixel_gradients, width * height, pixel);
                }
            }
        }

        if (!valid || local < 0 || local >= pixels || splat >= last)
            continue;
        float2 displacement;
        float gaussian;
        const float alpha = sample_alpha(mean, conic, x, y, displacement, gaussian);
        if (alpha < 1.0f / 255.0f)
            continue;

        const float one_minus_alpha = 1.0f - alpha;
        t /= one_minus_alpha;
        const float opacity_weight = alpha * t;
        const float color_loss = dot_rgb(color, g_rgb);
        const float d_alpha = t * (color_loss - remaining);
        remaining = alpha * color_loss + one_minus_alpha * remaining;

        dcolor.x += opacity_weight * g_rgb.x;
        dcolor.y += opacity_weight * g_rgb.y;
        dcolor.z += opacity_weight * g_rgb.z;
        const float d_gaussian = conic.w * d_alpha;
        const float gdx = gaussian * displacement.x;
        const float gdy = gaussian * displacement.y;
        const float mx = d_gaussian * (-gdx * conic.x - gdy * conic.y) * (0.5f * width);
        const float my = d_gaussian * (-gdy * conic.z - gdx * conic.y) * (0.5f * height);
        dm.x += mx;
        dm.y += my;
        dc.x += -0.5f * gdx * displacement.x * d_gaussian;
        dc.y += -0.5f * gdx * displacement.y * d_gaussian;
        dc.z += -0.5f * gdy * displacement.y * d_gaussian;
        do_p += gaussian * d_alpha;
        any = true;
    }

    if (any)
    {
        atomicAdd(&mean_grad[gaussian_id].x, dm.x);
        atomicAdd(&mean_grad[gaussian_id].y, dm.y);
        atomicAdd(&conic_grad[gaussian_id].x, dc.x);
        atomicAdd(&conic_grad[gaussian_id].y, dc.y);
        atomicAdd(&conic_grad[gaussian_id].w, dc.z);
        if (opacity_grad)
            atomicAdd(&opacity_grad[gaussian_id], do_p);
        if (color_grad)
        {
            atomicAdd(&color_grad[3 * gaussian_id], dcolor.x);
            atomicAdd(&color_grad[3 * gaussian_id + 1], dcolor.y);
            atomicAdd(&color_grad[3 * gaussian_id + 2], dcolor.z);
        }
    }
}
}
