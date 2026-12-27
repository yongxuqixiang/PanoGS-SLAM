# PanoGS-SLAM v2 (Real-Time & 4K Panoramic 3DGS SLAM)

**PanoGS-SLAM v2** accelerates the original IROS 2026 PanoGS-SLAM ([`../v1/`](../v1/), [IEEE Xplore](https://doi.org/10.1109/IROS61738.2026.11777007), [arXiv:2609.17387](https://arxiv.org/abs/2609.17387)) with a custom zero-sync panoramic CUDA engine and exact spherical backward differentiation:

- **10.3× total / 13.1× steady-state speedup** across all 5 full SynPano scenes at `960×480` (**11–57 FPS**, mean **26.3 FPS**) while **improving keyframe ATE (`5.77 → 5.27 mm`, `-8.7%`) and cutting full-trajectory ATE by 75% (`20.78 → 5.25 mm`)**, improving full-ERP PSNR (`29.33 → 29.42 dB`), SSIM (`0.864 → 0.873`), and LPIPS (`0.266 → 0.265`), and cutting map size by **34%** (`96k → 63k` Gaussians).
- **Real-time 4K (`4096×2048`) panoramic SLAM at 28–40 FPS** steady-state (mean **31.3 FPS**, **19.2–25.0 ms** P50 frame latency, **9.36 / 13.13 mm** mean KF / Full ATE) across all 5 SynPano scenes — **43.8× total / 126.4× steady-state faster** than `v1` at 4K on `example` (`11.55 s` vs. `506.42 s`, with **higher** full-ERP PSNR `27.18` vs. `26.74 dB`, lower KF ATE `4.61` vs. `8.41 mm`, and **-92%** Full ATE `4.54` vs. `58.17 mm`).
- **Zero manual flags required:** `v2/slam.py` auto-configures based on image resolution (`width < 2048` uses full-resolution tracking/mapping with config-proportional mapping budget; `width >= 2048` enables the 3-level 4K CUDA-Graph pyramid, SE(3) constant-velocity prediction, and half-res chunked multi-view mapping).

## Key Engineering & Mathematical Upgrades over v1

1. **Zero-Sync Panoramic CUDA Tracking Engine (`fast_engine.cu`)**
   - Packed 64-bit `(tile, depth, gid)` radix sort with `16×8` warp-reduced backward kernels and fused in-register $L_{\text{pano}}$ tracking loss + direct warp-reduced `dL_dtau` + fused Adam/SE(3) updates.
   - Bucketed-capacity **CUDA Graphs** eliminate per-iteration CPU launch overhead; at `width >= 2048`, a Nyquist-aligned 3-level panoramic pyramid (`/4 → /2 → 1×`) with BA-safe SE(3) constant-velocity prediction tracks 4K frames in ~20 ms.
2. **Single-Pass Multi-View Batched & Interruptible Mapping**
   - Activates all Gaussians once per iteration across the entire keyframe window, fuses multi-view backward + covariance backward + sparse GPU Adam, and splits views into interruptible chunks (`PANOGS_MAP_VIEW_CHUNK=2`) with frontend-priority idle yielding.
3. **Single-Process Threaded Backend & Pure-GPU Pipeline**
   - Replaces `mp.spawn` + CUDA IPC serialization with a dedicated-stream threaded backend (`snapshot_for_frontend` precomputing frozen `cov3D`/`rgb`/`opacity`), pure-GPU panoramic point-cloud extraction, async pinned-memory image prefetching, and strict FP32 BiFuse inference.
4. **Exact Panoramic Differentiation & `SO(3)` Precision Fixes**
   - Fixed upstream ODGS/v1 bugs in both `forward.cu`/`backward.cu` and `fast_engine.cu`: exact $J_o = W T \cdot \text{SQJ}$ covariance Jacobians, exact left-SE(3) rotation gradients (`p_c × gp` and `dJ₀ × j₀ + dJ₁ × j₁`), missing `/ denom²` in `dL_dtz`, swapped `(height, width)` arguments in `computeOmniCov2D`, pre-attenuation visibility (`T > 0.5`), and double-precision Rodrigues + Gram-Schmidt `SO(3)` projection in `applySE3Left` to eliminate cumulative float32 norm drift over long sequences.
5. **Bounded Gaussian Anisotropy & Online `Sim(3)` Non-Keyframe Pose Propagation**
   - Exact $J_o$ restores full-magnitude scale gradients; a volume-preserving log-scale anisotropy projection (`PANOGS_MAX_ANISO=2.0`) fused into the sparse GPU Adam step together with budget-matched scaling LR (`0.25×` at 960p, `1.0×` at 4K) and a panoramic initialization stall guard (`PANOGS_INIT_KF_STALL_FRAMES=15`) prevents needle splinters and map collapse on dense long sequences while preserving planar surface ellipses.
   - `NonKFPosePropagator` (`utils/nonkf_pose_prop.py`, `PANOGS_NONKF_PROP=sim3_bridge`) records zero-sync relative tracking steps and propagates backend BA keyframe corrections online to both bracketed segments (two-sided baseline-scale + `SE(3)` geodesic closure) and trailing frames, cutting full-trajectory ATE by **62–75%** at 960p (`20.78 → 5.25 mm`, matching KF ATE) and **33%** at 4K.

---

## Installation

```bash
cd v2

# 1. Create or activate your PyTorch + CUDA environment
conda env create -f environment.yml
conda activate panogs

# 2. Build the v2 CUDA extensions
#    Option A: build in-place (recommended if keeping v1 and v2 in the same conda env)
(cd submodules/odgs-gaussian-rasterization && python setup.py build_ext --inplace)
(cd submodules/simple-knn && python setup.py build_ext --inplace)

#    Option B: install into a dedicated v2 conda environment
pip install --no-build-isolation submodules/odgs-gaussian-rasterization
pip install --no-build-isolation submodules/simple-knn

# 3. Download BiFuse_Pretrained.pkl (~1 GB) from https://github.com/yuhsuanyeh/BiFuse
#    and place it in the repository root (../) or inside v2/.
```

## Quick Start

Shared datasets under `../datasets/` (including the bundled `../datasets/example/`) and `../BiFuse_Pretrained.pkl` are discovered automatically.

```bash
cd v2

# If built in-place (Option A), add the compiled submodules to PYTHONPATH:
export PYTHONPATH=submodules/odgs-gaussian-rasterization:submodules/simple-knn:.

# Standard 960x480 (zero manual flags)
python slam.py --config configs/pano/example.yaml
WANDB_MODE=disabled python slam.py --config configs/pano/example.yaml --eval

# 4K (4096x2048) real-time on the bundled example (auto-enables 4K pyramid engine)
python slam.py --config configs/pano/example_4k.yaml

# SynPano full scenes (place SynPano under ../datasets/SynPano/<scene>)
WANDB_MODE=disabled python slam.py --config configs/pano/SynPano_livingroom.yaml --eval
WANDB_MODE=disabled python slam.py --config configs/pano/SynPano_meetingroom.yaml --eval
WANDB_MODE=disabled python slam.py --config configs/pano/SynPano_apartment.yaml --eval
WANDB_MODE=disabled python slam.py --config configs/pano/SynPano_washroom.yaml --eval
WANDB_MODE=disabled python slam.py --config configs/pano/SynPano_jodo.yaml --eval
```

### Optional Runtime Presets & Overrides

All v2 settings are automatically selected from `Dataset.width` and `Training.mapping_itr_num`, and remain individually overridable via environment variables:

| Environment Variable | Default (`width < 2048`) | Default (`width >= 2048`, 4K) | Description |
|---|---|---|---|
| `PANOGS_4K_REALTIME` | — | `hq` (`fast` / `ultra`) | Optional 4K speed/quality preset (`ultra` enables tile subsampling `0.60` & `8` steady KF iters) |
| `PANOGS_FAST_ENGINE` | `1` | `1` | Set to `0` to fall back to the stock PyTorch/CUDA path |
| `PANOGS_STEADY_KF_ITERS` | `clamp(mapping_itr_num // 4, 10, 40)` | `10` (`8` in `ultra`) | Mapping iterations per steady-state keyframe |
| `PANOGS_BACKEND_IDLE_MAX` | `clamp(mapping_itr_num // 8, 10, 20)` | `0` | Max idle mapping iterations between keyframes |
| `PANOGS_MAP_SCALE_DIV` | `1` | `2` | Spatial downscale factor for steady-state mapping |
| `PANOGS_MAX_ANISO` | `2.0` | `2.0` | Volume-preserving log-scale anisotropy bound (`<= 1.0` disables) |
| `PANOGS_SCALING_LR_SCALE` | `0.25` | `1.0` | Scaling learning-rate multiplier matched to per-KF mapping budget |
| `PANOGS_NONKF_PROP` | `sim3_bridge` | `sim3_bridge` | Online non-KF BA pose propagation (`none` / `ref_se3` / `se3_bridge` / `sim3_bridge`) |

---

## Experiments: PanoGS-SLAM v2 vs. v1

All `v1` and `v2` results below are evaluated under the same settings on a single NVIDIA RTX 4090 GPU (with zero manual environment flags for `v2`). Minor differences from the numbers reported in the paper are due to the change in experimental platform.

### 1. SynPano Benchmark at 960×480 (5-Scene Mean)

| Dataset | Ver. | Time [s] ↓ | Steady FPS ↑ | KF ATE [mm] ↓ | Full ATE [mm] ↓ | Viewport (PSNR↑ / SSIM↑ / LPIPS↓) | Full-ERP (PSNR↑ / SSIM↑ / LPIPS↓) | Gaussians |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **SynPano Mean (5 scenes)** | v1 | 256.2 | 2.01 | 5.77 | 20.78 | **31.36** / 0.926 / **0.181** | 29.33 / 0.864 / 0.266 | 96,117 |
| **SynPano Mean (5 scenes)** | **v2** | **24.9** (`10.3×`) | **26.25** (`13.1×`) | **5.27** | **5.25** (`-75%`) | 31.19 / **0.927** / 0.187 | **29.42** / **0.873** / **0.265** | **63,200** (`-34%`) |

### 2. 4K (`4096×2048`, `pcd_ds=64`) Real-Time Panoramic SLAM

On `example` (80 frames @ `4096×2048`), direct `v1` vs. `v2` comparison on the same RTX 4090:

| Scene (4096×2048) | Ver. | Total Time [s] ↓ | Total FPS ↑ | Steady FPS ↑ | P50 Latency [ms] ↓ | KF / Full ATE [mm] ↓ | Full-ERP (PSNR↑ / SSIM↑ / LPIPS↓) | Gaussians |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `example` (80f) | v1 | 506.42 | 0.16 | 0.28 | 4048.6 | 8.41 / 58.17 | 26.74 / 0.830 / 0.368 | 160,718 |
| `example` (80f) | **v2** | **11.55** (`43.8×`) | **6.93** | **34.89** (`126.4×`) | **20.62** (`196.3×`) | **4.61 / 4.54** (`-92%`) | **27.18** / **0.849** / **0.365** | **61,313** |

All 5 full SynPano scenes at `4096×2048` (`v2`, zero manual flags):

| Scene (Frames) | Total Time [s] ↓ | Total FPS ↑ | Steady FPS ↑ | P50 Latency [ms] ↓ | KF / Full ATE [mm] ↓ | Viewport PSNR ↑ | Full-ERP (PSNR↑ / SSIM↑ / LPIPS↓) | Gaussians |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `livingroom` (196) | 17.45 | 11.23 | **29.85** | 23.71 | 3.96 / 9.62 | 32.03 | 29.92 / 0.893 / 0.196 | 128,479 |
| `meetingroom` (499) | 26.59 | 18.77 | **28.14** | 24.96 | 12.80 / 14.13 | 22.73 | 24.73 / 0.826 / 0.413 | 90,523 |
| `apartment` (217) | 18.30 | 11.86 | **29.21** | 24.22 | 3.77 / 16.03 | 27.01 | 27.69 / 0.850 / 0.265 | 115,714 |
| `washroom` (551) | 21.98 | 25.07 | **40.00** | 19.16 | 8.71 / 8.10 | 34.54 | 31.53 / 0.918 / 0.255 | 153,608 |
| `jodo` (511) | 28.16 | 18.15 | **29.45** | 24.71 | 17.56 / 17.79 | 24.73 | 26.40 / 0.846 / 0.321 | 115,676 |
| **SynPano 4K Mean** | **22.50** | **17.01** | **31.33** | **23.35** | **9.36 / 13.13** | **28.21** | **28.05 / 0.867 / 0.290** | **120,800** |
