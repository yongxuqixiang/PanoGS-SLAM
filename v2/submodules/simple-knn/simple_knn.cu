/*
 * Copyright (C) 2023, Inria
 * GRAPHDECO research group, https://team.inria.fr/graphdeco
 * All rights reserved.
 *
 * Stream-aware, zero-sync, persistent-workspace SimpleKNN (eliminates
 * default-stream serialization, blocking cudaMemcpy, and per-call cudaMalloc/cudaFree).
 */

#define BOX_SIZE 1024

#include "cuda_runtime.h"
#include "device_launch_parameters.h"
#include "simple_knn.h"
#include <cfloat>
#include <cstdint>
#include <algorithm>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <cub/cub.cuh>
#include <cub/device/device_radix_sort.cuh>
#include <cuda_runtime_api.h>
#define __CUDACC__
#include <cooperative_groups.h>
#include <cooperative_groups/reduce.h>

namespace cg = cooperative_groups;

struct CustomMin
{
	__device__ __forceinline__
		float3 operator()(const float3& a, const float3& b) const {
		return { min(a.x, b.x), min(a.y, b.y), min(a.z, b.z) };
	}
};

struct CustomMax
{
	__device__ __forceinline__
		float3 operator()(const float3& a, const float3& b) const {
		return { max(a.x, b.x), max(a.y, b.y), max(a.z, b.z) };
	}
};

__host__ __device__ uint32_t prepMorton(uint32_t x)
{
	x = (x | (x << 16)) & 0x030000FF;
	x = (x | (x << 8)) & 0x0300F00F;
	x = (x | (x << 4)) & 0x030C30C3;
	x = (x | (x << 2)) & 0x09249249;
	return x;
}

__host__ __device__ uint32_t coord2Morton(float3 coord, float3 minn, float3 maxx)
{
	float dx = maxx.x - minn.x;
	float dy = maxx.y - minn.y;
	float dz = maxx.z - minn.z;
	float nx = (dx > 1e-12f) ? ((coord.x - minn.x) / dx) : 0.0f;
	float ny = (dy > 1e-12f) ? ((coord.y - minn.y) / dy) : 0.0f;
	float nz = (dz > 1e-12f) ? ((coord.z - minn.z) / dz) : 0.0f;
	uint32_t x = prepMorton(static_cast<uint32_t>(fminf(fmaxf(nx, 0.0f), 1.0f) * ((1 << 10) - 1)));
	uint32_t y = prepMorton(static_cast<uint32_t>(fminf(fmaxf(ny, 0.0f), 1.0f) * ((1 << 10) - 1)));
	uint32_t z = prepMorton(static_cast<uint32_t>(fminf(fmaxf(nz, 0.0f), 1.0f) * ((1 << 10) - 1)));

	return x | (y << 1) | (z << 2);
}

__global__ void coord2MortonAndIota(int P, const float3* __restrict__ points, const float3* __restrict__ d_minn, const float3* __restrict__ d_maxx, uint32_t* __restrict__ codes, uint32_t* __restrict__ indices)
{
	auto idx = cg::this_grid().thread_rank();
	if (idx >= P)
		return;

	codes[idx] = coord2Morton(points[idx], *d_minn, *d_maxx);
	indices[idx] = static_cast<uint32_t>(idx);
}

struct MinMax
{
	float3 minn;
	float3 maxx;
};

__global__ void boxMinMax(uint32_t P, const float3* __restrict__ points, const uint32_t* __restrict__ indices, MinMax* __restrict__ boxes)
{
	auto idx = cg::this_grid().thread_rank();

	MinMax me;
	if (idx < P)
	{
		me.minn = points[indices[idx]];
		me.maxx = points[indices[idx]];
	}
	else
	{
		me.minn = { FLT_MAX, FLT_MAX, FLT_MAX };
		me.maxx = { -FLT_MAX,-FLT_MAX,-FLT_MAX };
	}

	__shared__ MinMax redResult[BOX_SIZE];

	for (int off = BOX_SIZE / 2; off >= 1; off /= 2)
	{
		if (threadIdx.x < 2 * off)
			redResult[threadIdx.x] = me;
		__syncthreads();

		if (threadIdx.x < off)
		{
			MinMax other = redResult[threadIdx.x + off];
			me.minn.x = min(me.minn.x, other.minn.x);
			me.minn.y = min(me.minn.y, other.minn.y);
			me.minn.z = min(me.minn.z, other.minn.z);
			me.maxx.x = max(me.maxx.x, other.maxx.x);
			me.maxx.y = max(me.maxx.y, other.maxx.y);
			me.maxx.z = max(me.maxx.z, other.maxx.z);
		}
		__syncthreads();
	}

	if (threadIdx.x == 0)
		boxes[blockIdx.x] = me;
}

__device__ __host__ float distBoxPoint(const MinMax& box, const float3& p)
{
	float3 diff = { 0, 0, 0 };
	if (p.x < box.minn.x || p.x > box.maxx.x)
		diff.x = min(abs(p.x - box.minn.x), abs(p.x - box.maxx.x));
	if (p.y < box.minn.y || p.y > box.maxx.y)
		diff.y = min(abs(p.y - box.minn.y), abs(p.y - box.maxx.y));
	if (p.z < box.minn.z || p.z > box.maxx.z)
		diff.z = min(abs(p.z - box.minn.z), abs(p.z - box.maxx.z));
	return diff.x * diff.x + diff.y * diff.y + diff.z * diff.z;
}

template<int K>
__device__ void updateKBest(const float3& ref, const float3& point, float* knn)
{
	float3 d = { point.x - ref.x, point.y - ref.y, point.z - ref.z };
	float dist = d.x * d.x + d.y * d.y + d.z * d.z;
	for (int j = 0; j < K; j++)
	{
		if (knn[j] > dist)
		{
			float t = knn[j];
			knn[j] = dist;
			dist = t;
		}
	}
}

__global__ void boxMeanDist(uint32_t P, const float3* __restrict__ points, const uint32_t* __restrict__ indices, const MinMax* __restrict__ boxes, float* __restrict__ dists)
{
	int idx = cg::this_grid().thread_rank();
	if (idx >= P)
		return;

	float3 point = points[indices[idx]];
	float best[3] = { FLT_MAX, FLT_MAX, FLT_MAX };

	for (int i = max(0, idx - 3); i <= min(int(P) - 1, idx + 3); i++)
	{
		if (i == idx)
			continue;
		updateKBest<3>(point, points[indices[i]], best);
	}

	float reject = best[2];
	best[0] = FLT_MAX;
	best[1] = FLT_MAX;
	best[2] = FLT_MAX;

	for (int b = 0; b < (int(P) + BOX_SIZE - 1) / BOX_SIZE; b++)
	{
		MinMax box = boxes[b];
		float dist = distBoxPoint(box, point);
		if (dist > reject || dist > best[2])
			continue;

		for (int i = b * BOX_SIZE; i < min(int(P), (b + 1) * BOX_SIZE); i++)
		{
			if (i == idx)
				continue;
			updateKBest<3>(point, points[indices[i]], best);
		}
	}
	dists[indices[idx]] = (best[0] + best[1] + best[2]) / 3.0f;
}

__global__ void smallKnnKernel(int P, const float3* __restrict__ points, float* __restrict__ dists)
{
	int idx = blockIdx.x * blockDim.x + threadIdx.x;
	if (idx >= P) return;
	if (P <= 1) { dists[idx] = 1e-7f; return; }
	float3 p = points[idx];
	float sum = 0.0f;
	int cnt = 0;
	for (int j = 0; j < P; ++j) {
		if (j == idx) continue;
		float dx = points[j].x - p.x;
		float dy = points[j].y - p.y;
		float dz = points[j].z - p.z;
		sum += dx * dx + dy * dy + dz * dz;
		cnt++;
	}
	dists[idx] = (cnt > 0) ? (sum / float(cnt)) : 1e-7f;
}

namespace {

struct KnnWorkspace {
	void* buf = nullptr;
	size_t cap = 0;
	int device = 0;
	bool is_async = false;

	~KnnWorkspace() {
		if (buf) {
			cudaSetDevice(device);
			cudaFree(buf);
		}
	}

	char* ensure(size_t bytes, cudaStream_t stream) {
		if (bytes <= cap) return static_cast<char*>(buf);
		size_t alloc = std::max(bytes, cap + (cap >> 1));
		alloc = (alloc + 255u) & ~size_t(255u);
		void* next_ptr = nullptr;
		cudaError_t err = cudaMallocAsync(&next_ptr, alloc, stream);
		if (err == cudaSuccess) {
			if (buf) {
				if (is_async) {
					cudaFreeAsync(buf, stream);
				} else {
					cudaStreamSynchronize(stream);
					cudaFree(buf);
				}
			}
			buf = next_ptr;
			cap = alloc;
			is_async = true;
			return static_cast<char*>(buf);
		}
		cudaGetLastError();
		if (buf) {
			cudaError_t serr = cudaStreamSynchronize(stream);
			if (serr != cudaSuccess) throw std::runtime_error(cudaGetErrorString(serr));
		}
		cudaError_t merr = cudaMalloc(&next_ptr, alloc);
		if (merr != cudaSuccess) {
			throw std::runtime_error(std::string("simple_knn cudaMalloc failed: ") + cudaGetErrorString(merr));
		}
		if (buf) cudaFree(buf);
		buf = next_ptr;
		cap = alloc;
		is_async = false;
		return static_cast<char*>(buf);
	}
};

struct KnnKey {
	int device;
	uintptr_t stream;
	bool operator==(const KnnKey& o) const { return device == o.device && stream == o.stream; }
};
struct KnnKeyHash {
	size_t operator()(const KnnKey& k) const {
		return std::hash<int>()(k.device) ^ (std::hash<uintptr_t>()(k.stream) << 1);
	}
};

static std::mutex g_knn_mu;
static std::unordered_map<KnnKey, std::unique_ptr<KnnWorkspace>, KnnKeyHash> g_knn_ws;

static KnnWorkspace& getKnnWorkspace(int device, cudaStream_t stream) {
	std::lock_guard<std::mutex> lk(g_knn_mu);
	KnnKey key{device, reinterpret_cast<uintptr_t>(stream)};
	auto& ptr = g_knn_ws[key];
	if (!ptr) {
		ptr = std::make_unique<KnnWorkspace>();
		ptr->device = device;
	}
	return *ptr;
}

template <typename T>
static inline void knnCarve(char*& p, T*& out, size_t count, size_t align = 128) {
	uintptr_t addr = (reinterpret_cast<uintptr_t>(p) + align - 1) & ~(align - 1);
	out = reinterpret_cast<T*>(addr);
	p = reinterpret_cast<char*>(out + count);
}

}  // namespace

void SimpleKNN::knn(int P, float3* points, float* meanDists, cudaStream_t stream)
{
	if (P <= 0) return;
	if (P < 4) {
		smallKnnKernel<<<1, 32, 0, stream>>>(P, points, meanDists);
		return;
	}

	int device = 0;
	cudaGetDevice(&device);
	auto& ws = getKnnWorkspace(device, stream);

	size_t red_min_bytes = 0, red_max_bytes = 0, sort_bytes = 0;
	float3 init_min = { FLT_MAX, FLT_MAX, FLT_MAX };
	float3 init_max = { -FLT_MAX, -FLT_MAX, -FLT_MAX };
	cub::DeviceReduce::Reduce(nullptr, red_min_bytes, points, (float3*)nullptr, P, CustomMin(), init_min, stream);
	cub::DeviceReduce::Reduce(nullptr, red_max_bytes, points, (float3*)nullptr, P, CustomMax(), init_max, stream);
	cub::DeviceRadixSort::SortPairs(nullptr, sort_bytes, (uint32_t*)nullptr, (uint32_t*)nullptr, (uint32_t*)nullptr, (uint32_t*)nullptr, P, 0, 32, stream);
	size_t temp_bytes = std::max(sort_bytes, std::max(red_min_bytes, red_max_bytes));

	uint32_t num_boxes = (uint32_t(P) + BOX_SIZE - 1) / BOX_SIZE;

	float3 *d_minn = nullptr, *d_maxx = nullptr;
	uint32_t *d_morton = nullptr, *d_morton_sorted = nullptr, *d_indices = nullptr, *d_indices_sorted = nullptr;
	MinMax* d_boxes = nullptr;
	char* d_temp = nullptr;
	{
		char* probe = nullptr;
		knnCarve(probe, d_minn, 1);
		knnCarve(probe, d_maxx, 1);
		knnCarve(probe, d_morton, size_t(P));
		knnCarve(probe, d_morton_sorted, size_t(P));
		knnCarve(probe, d_indices, size_t(P));
		knnCarve(probe, d_indices_sorted, size_t(P));
		knnCarve(probe, d_boxes, size_t(num_boxes));
		knnCarve(probe, d_temp, temp_bytes + 128);
		char* base = ws.ensure(reinterpret_cast<size_t>(probe) + 256, stream);
		knnCarve(base, d_minn, 1);
		knnCarve(base, d_maxx, 1);
		knnCarve(base, d_morton, size_t(P));
		knnCarve(base, d_morton_sorted, size_t(P));
		knnCarve(base, d_indices, size_t(P));
		knnCarve(base, d_indices_sorted, size_t(P));
		knnCarve(base, d_boxes, size_t(num_boxes));
		knnCarve(base, d_temp, temp_bytes + 128);
	}

	cub::DeviceReduce::Reduce(d_temp, red_min_bytes, points, d_minn, P, CustomMin(), init_min, stream);
	cub::DeviceReduce::Reduce(d_temp, red_max_bytes, points, d_maxx, P, CustomMax(), init_max, stream);

	coord2MortonAndIota<<<(P + 255) / 256, 256, 0, stream>>>(P, points, d_minn, d_maxx, d_morton, d_indices);

	cub::DeviceRadixSort::SortPairs(d_temp, sort_bytes, d_morton, d_morton_sorted, d_indices, d_indices_sorted, P, 0, 32, stream);

	boxMinMax<<<num_boxes, BOX_SIZE, 0, stream>>>(P, points, d_indices_sorted, d_boxes);
	boxMeanDist<<<num_boxes, BOX_SIZE, 0, stream>>>(P, points, d_indices_sorted, d_boxes, meanDists);
}
