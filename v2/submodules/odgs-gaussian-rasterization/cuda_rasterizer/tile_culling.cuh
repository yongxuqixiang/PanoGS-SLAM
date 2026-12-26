#pragma once

#include "conic_tile_rows.cuh"

namespace TileCulling
{
template<class Emit>
__device__ void visitRows(const ConicTileRows& bounds, dim3 grid, const bool* active_tiles, Emit emit)
{
	for (uint32_t y = bounds.lower.y; y < bounds.upper.y; ++y)
	{
		const uint2 span = bounds.span(y);
		for (uint32_t x = span.x; x < span.y; ++x)
		{
			const uint32_t tile = y * grid.x + x;
			if (!active_tiles || active_tiles[tile])
				emit(tile);
		}
	}
}


struct Bounds
{
	float2 center;
	float4 conic;
	float cutoff;
	bool test_ellipse;

	__device__ Bounds(float2 center, float4 conic, bool enabled)
		: center(center), conic(conic), cutoff(0.f), test_ellipse(false)
	{
		// The conic is evaluated in ERP pixel coordinates by the released shader.
		// Keep uncertain or ill-conditioned conics on the rectangular path.
		const float cross2 = conic.y * conic.y;
		const float diag = conic.x * conic.z;
		if (enabled && isfinite(conic.w) && isfinite(diag) && conic.x > 0.f
			&& conic.z > 0.f && diag - cross2 > 1e-3f * diag)
		{
			test_ellipse = true;
			cutoff = 2.f * logf(fmaxf(conic.w * 255.f, 1e-20f));
		}
	}

	__device__ bool overlaps(uint32_t x0, uint32_t y0, uint32_t x1, uint32_t y1, int width, int height) const
	{
		if (!test_ellipse)
			return true;
		if (cutoff < -1e-4f)
			return false;

		const float left = center.x - float(min(x1 * BLOCK_X, uint32_t(width)) - 1);
		const float right = center.x - float(x0 * BLOCK_X);
		const float top = center.y - float(min(y1 * BLOCK_Y, uint32_t(height)) - 1);
		const float bottom = center.y - float(y0 * BLOCK_Y);
		if (left <= 0.f && right >= 0.f && top <= 0.f && bottom >= 0.f)
			return true;

		const float slope_x = -conic.y / conic.x;
		const float slope_y = -conic.y / conic.z;
		const float xt = fminf(right, fmaxf(left, slope_x * top));
		const float xb = fminf(right, fmaxf(left, slope_x * bottom));
		const float yl = fminf(bottom, fmaxf(top, slope_y * left));
		const float yr = fminf(bottom, fmaxf(top, slope_y * right));
		const float minimum = fminf(fminf(quadratic(xt, top), quadratic(xb, bottom)),
			fminf(quadratic(left, yl), quadratic(right, yr)));
		// A positive margin covers arithmetic differences at the alpha cutoff.
		return !(minimum > cutoff + 1e-3f * (1.f + fabsf(cutoff)));
	}

private:
	__device__ float quadratic(float x, float y) const
	{
		return conic.x * x * x + conic.z * y * y + 2.f * conic.y * x * y;
	}
};

template<class Emit>
__device__ void visit(const Bounds& bounds, uint2 first, uint2 last, dim3 grid,
	int width, int height, const bool* active_tiles, Emit emit)
{
	// Keep the stock rectangle and its seam convention. Parent groups reject
	// empty regions before fine tile checks and emit the original tile IDs.
	constexpr uint32_t group = 2;
	for (uint32_t y = first.y; y < last.y; y += group)
	{
		const uint32_t y1 = min(y + group, last.y);
		for (uint32_t x = first.x; x < last.x; x += group)
		{
			const uint32_t x1 = min(x + group, last.x);
			if (!bounds.overlaps(x, y, x1, y1, width, height))
				continue;
			const bool single = x1 == x + 1 && y1 == y + 1;
			for (uint32_t tile_y = y; tile_y < y1; ++tile_y)
				for (uint32_t tile_x = x; tile_x < x1; ++tile_x)
				{
					const uint32_t id = tile_y * grid.x + tile_x;
					if (active_tiles && !active_tiles[id])
						continue;
					if (single || bounds.overlaps(tile_x, tile_y, tile_x + 1, tile_y + 1, width, height))
						emit(id);
				}
		}
	}
}
}
