#pragma once

#include "auxiliary.h"

// Enclose the stock shader's alpha support, intersected with its stock rectangle.
struct ConicTileRows
{
    uint2 lower, upper;
    float2 mean;
    bool use_ellipse = false;
    float cutoff_squared, inv_a, slope, schur, y_radius, y_at_rightmost;

    __device__ ConicTileRows(float2 center, float4 conic, uint2 lo, uint2 hi, bool enabled)
        : lower(lo), upper(hi), mean(center)
    {
        if (!enabled)
            return;
        if (conic.w < 1.0f / 255.0f)
        {
            upper = lower;
            return;
        }
        if ((upper.x - lower.x) * (upper.y - lower.y) <= 1)
            return;
        const float ac = conic.x * conic.z;
        const float determinant = fmaf(-conic.y, conic.y, ac);
        if (!(conic.x > 0.0f && conic.z > 0.0f && isfinite(ac)
            && determinant > 0.01f * ac && isfinite(conic.w)))
            return;

        // Slightly expand the cutoff to accommodate float rounding in binning and blending.
        cutoff_squared = 2.0f * logf(conic.w * 255.0f) + 0.02f;
        inv_a = 1.0f / conic.x;
        slope = -conic.y * inv_a;
        schur = determinant * inv_a;
        y_radius = sqrtf(cutoff_squared / schur);
        const float x_radius = sqrtf(cutoff_squared * conic.z / determinant);
        y_at_rightmost = -(conic.y / conic.z) * x_radius;
        if (!isfinite(y_radius) || !isfinite(x_radius) || x_radius > 1e6f || y_radius > 1e6f)
            return;
        use_ellipse = true;
        const float tile_lo = (mean.y - y_radius - 0.01f) / BLOCK_Y;
        const float tile_hi = (mean.y + y_radius + 0.01f) / BLOCK_Y;
        lower.y = max(int(lower.y), __float2int_rd(tile_lo));
        upper.y = max(lower.y, static_cast<unsigned>(max(0, min(int(upper.y), __float2int_rd(tile_hi) + 1))));
    }

    __device__ uint2 span(int row) const
    {
        if (!use_ellipse)
            return make_uint2(lower.x, upper.x);

        const float y0 = fmaxf(-y_radius, row * BLOCK_Y - mean.y - 0.01f);
        const float y1 = fminf(y_radius, (row + 1) * BLOCK_Y - mean.y + 0.01f);
        const float left_y = fminf(fmaxf(-y_at_rightmost, y0), y1);
        const float right_y = fminf(fmaxf(y_at_rightmost, y0), y1);
        const float x0 = mean.x + slope * left_y - half_width(left_y) - 0.01f;
        const float x1 = mean.x + slope * right_y + half_width(right_y) + 0.01f;
        const int first = max(int(lower.x), __float2int_rd(x0 / BLOCK_X));
        const int end = min(int(upper.x), __float2int_rd(x1 / BLOCK_X) + 1);
        return make_uint2(first, max(first, end));
    }

    __device__ unsigned count() const
    {
        if (!use_ellipse)
            return (upper.x - lower.x) * (upper.y - lower.y);
        unsigned total = 0;
        for (int y = lower.y; y < upper.y; ++y)
        {
            const auto interval = span(y);
            total += interval.y - interval.x;
        }
        return total;
    }

private:
    __device__ float half_width(float y) const
    {
        return sqrtf(fmaxf(0.0f, fmaf(-schur, y * y, cutoff_squared)) * inv_a);
    }
};
