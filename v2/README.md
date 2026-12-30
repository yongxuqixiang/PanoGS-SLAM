# PanoGS-SLAM v2 (Real-Time & 4K Panoramic 3DGS SLAM)

**PanoGS-SLAM v2** accelerates the original IROS 2026 PanoGS-SLAM ([`../v1/`](../v1/), [IEEE Xplore](https://doi.org/10.1109/IROS61738.2026.11777007), [arXiv:2609.17387](https://arxiv.org/abs/2609.17387)) with a custom stream-fused panoramic CUDA-Graph engine and exact spherical backward differentiation:

- **19.4× total speedup** across all 5 full SynPano scenes at `960×480` with **zero BiFuse weights required** (`256.2 s → 13.19 s`, **21.3–54.8 FPS**, mean **31.02 FPS**) while **cutting keyframe ATE by 20.6% (`5.77 → 4.58 mm`) and full-trajectory ATE by 73.6% (`20.78 → 5.49 mm`)**, boosting `3×120°` pinhole viewport quality (**32.50 / 0.943 / 0.124** vs. `31.36 / 0.926 / 0.181`), boosting full-ERP quality (**30.75 / 0.894 / 0.193** vs. `29.33 / 0.864 / 0.266`), and shrinking map size by **6.7%** (`96.1k → 89.7k` Gaussians).
- **Real-time 4K (`4096×2048`) panoramic SLAM at 28–40 FPS** steady-state (mean **31.3 FPS steady-state / 17.0 FPS total**, **19.2–25.0 ms** P50 frame latency, **9.36 / 13.13 mm** mean KF / Full ATE) across all 5 SynPano scenes — **43.8× total / 126.4× steady-state faster** than `v1` at 4K on `example` (`11.55 s` vs. `506.42 s`, with **higher** full-ERP PSNR `27.18` vs. `26.74 dB`, lower KF ATE `4.61` vs. `8.41 mm`, and **-92%** Full ATE `4.54` vs. `58.17 mm`).
- **Resolution-aware auto-configuration:** `v2/slam.py` auto-configures based on image resolution (`width < 2048` uses pure-geometry `GeoInit`, 2-level CV-adaptive CUDA-Graph tracking, fused prune visibility, and full-res mapping; `width >= 2048` enables the 3-level 4K CUDA-Graph pyramid, SE(3) constant-velocity prediction, and half-res chunked multi-view mapping).

## Key Engineering & Mathematical Upgrades over v1

1. **Stream-Fused Panoramic CUDA-Graph Tracking Engine (`fast_engine.cu`)**
   - Packed 64-bit `(tile, depth, gid)` radix sort with `16×8` warp-reduced backward kernels and fused in-register $L_{\text{pano}}$ tracking loss + direct warp-reduced `dL_dtau` + fused Adam/SE(3) updates.
   - Bucketed-capacity **CUDA Graphs** eliminate per-iteration CPU launch overhead and per-iteration host syncs during tracking; at `width >= 2048`, a Nyquist-aligned 3-level panoramic pyramid (`/4 → /2 → 1×`) with BA-safe SE(3) constant-velocity prediction tracks 4K frames in ~20 ms.
2. **Single-Pass Multi-View Batched & Interruptible Mapping**
   - Activates all Gaussians once per iteration across the entire keyframe window, fuses multi-view backward + covariance backward + sparse GPU Adam, and splits views into interruptible chunks (`PANOGS_MAP_VIEW_CHUNK=2`) with frontend-priority idle yielding.
3. **Single-Process Threaded Backend & Pure-GPU Pipeline**
   - Replaces `mp.spawn` + CUDA IPC serialization with a dedicated-stream threaded backend (`snapshot_for_frontend` precomputing frozen `cov3D`/`rgb`/`opacity`), pure-GPU panoramic point-cloud extraction, async pinned-memory image prefetching, and strict FP32 BiFuse inference.
4. **Exact Panoramic Differentiation & `SO(3)` Precision Fixes**
   - Fixed upstream ODGS/v1 bugs in both `forward.cu`/`backward.cu` and `fast_engine.cu`: exact $J_o = W T \cdot \text{SQJ}$ covariance Jacobians, exact left-SE(3) rotation gradients (`p_c × gp` and `dJ₀ × j₀ + dJ₁ × j₁`), missing `/ denom²` in `dL_dtz`, swapped `(height, width)` arguments in `computeOmniCov2D`, pre-attenuation visibility (`T > 0.5`), and double-precision Rodrigues + Gram-Schmidt `SO(3)` projection in `applySE3Left` to eliminate cumulative float32 norm drift over long sequences.
5. **Bounded Gaussian Anisotropy & Online `Sim(3)` Non-Keyframe Pose Propagation**
   - Exact $J_o$ restores full-magnitude scale gradients; a volume-preserving log-scale anisotropy projection (`PANOGS_MAX_ANISO=2.0`) fused into the sparse GPU Adam step together with budget-matched scaling LR (`0.50×` at 960p, `1.0×` at 4K) and a panoramic initialization stall guard (`PANOGS_INIT_KF_STALL_FRAMES=12`) prevents needle splinters and map collapse on dense long sequences while preserving planar surface ellipses.
   - `NonKFPosePropagator` (`utils/nonkf_pose_prop.py`, `PANOGS_NONKF_PROP=sim3_bridge`) records zero-sync relative tracking steps and propagates backend BA keyframe corrections online to both bracketed segments (two-sided baseline-scale + `SE(3)` geodesic closure) and trailing frames, using zero-sync GPU trailing propagation (`propagate_trailing_gpu`) online and full float64 `Sim(3)` closure at sequence end — cutting full-trajectory ATE by **74%** at 960p (`20.78 → 5.49 mm`) and **33%** at 4K.
6. **Pure-Geometry Panoramic Two-View Initialization & Ghost-Shell Pruning (`utils/pano_geo_init.py`)**
   - Eliminates the mandatory BiFuse neural depth prior by default (`PANOGS_DEPTH_MODE=geo_init`): runs ORB + `cornerSubPix` + vectorized CPU `9×9` `eigh` spherical 8-point MSAC + 3-pass Huber-IRLS DLT + closed-form $S^2$ triangulation + GPU circular Pull-Push inverse-depth inpainting + 8-neighbor bilateral smoothing in **`~70 ms` warm** (`145–212 ms` cold, zero OpenCV OpenCL probe stall, zero neural weights, zero GT pose read).
   - Enables post-init occluded-point pruning (`PANOGS_INIT_PRUNE_COVIZ=1`) and guarded local-window occluded pruning (`PANOGS_LOCAL_OCC_PRUNE=1`) to eliminate persistent Frame-0 ghost shells (`apartment` occluded `[1.6, 2.4] m` shell reduced by **44%**), plus an init KF-insertion stall guard (`PANOGS_INIT_KF_STALL_FRAMES=12`) that prevents single-KF deadlocks on coarse `pcd_downsample_init=32` scenes.
7. **Online Anti-Needle Surfel Regularization & Optional 5 s Hole-Seeded Refinement (`--refine`)**
   - Adds online anti-needle surfel scale regularization (`PANOGS_SURFEL_REG=1`, `PANOGS_MAX_ELONG=2.2`, `PANOGS_MAX_FLAT=6.0`), random-background mapping (`PANOGS_RANDOM_BG_MAP=1`), and an opacity prune floor (`PANOGS_MIN_OPACITY=0.25`) to suppress floaters and thin needles while keeping off-trajectory holes `<0.3%`.
   - Passing `--refine` (`PANOGS_POST_REFINE=1`) runs an optional ~5 s hole-seeded post-SLAM surfel refinement pass (`_hole_seed_keyframes`) for even sharper maps.

---

## Installation

```bash
cd v2

# 1. Create or activate your PyTorch + CUDA environment
conda env create -f environment.yml
conda activate panogs

#    Ensure PyTorch's CUDA major version matches your local `nvcc --version` (and `g++` is installed).
#    Recent PyPI PyTorch wheels default to CUDA 13; on CUDA 12.x run after activating `panogs`:
#    pip install --force-reinstall torch torchvision --index-url https://download.pytorch.org/whl/cu124

# 2. Build the v2 CUDA extensions
#    Option A: build in-place (recommended if keeping v1 and v2 in the same conda env)
(cd submodules/odgs-gaussian-rasterization && python setup.py build_ext --inplace)
(cd submodules/simple-knn && python setup.py build_ext --inplace)

#    Option B: install into a dedicated v2 conda environment
pip install --no-build-isolation submodules/odgs-gaussian-rasterization
pip install --no-build-isolation submodules/simple-knn

# 3. (Optional) BiFuse_Pretrained.pkl is NOT required by default in v2 (pure-geometry GeoInit is default).
#    To opt back into BiFuse depth priors, download BiFuse_Pretrained.pkl (~1 GB) from
#    https://github.com/yuhsuanyeh/BiFuse and place it in ../ (or v2/), then run with PANOGS_DEPTH_MODE=bifuse_fp32.
```

## Quick Start

Shared datasets under `../datasets/` (including the bundled `../datasets/example/`) and `../BiFuse_Pretrained.pkl` are discovered automatically. Both `slam.py` and `tools/eval_panoramic_rendering_metrics.py` automatically prefer locally built in-place CUDA extensions (Option A) when present.

```bash
cd v2

# Standard 960x480 (zero manual flags, no BiFuse weights required)
python slam.py --config configs/pano/example.yaml
WANDB_MODE=disabled python slam.py --config configs/pano/example.yaml --eval
python slam.py --config configs/pano/example.yaml --refine   # optional ~5 s hole-seeded surfel refinement

# 4K (4096x2048) real-time on the bundled example (auto-enables 4K pyramid engine)
python slam.py --config configs/pano/example_4k.yaml

# SynPano full scenes: first convert official groundtruth.txt into sorted JSON files for each scene
for scene in livingroom meetingroom apartment washroom jodo; do
    python tools/format.py --gt "../datasets/SynPano/$scene/groundtruth.txt" \
        --output-dir "../datasets/SynPano/$scene" --width 1920 --height 960
done

WANDB_MODE=disabled python slam.py --config configs/pano/SynPano_livingroom.yaml --eval
WANDB_MODE=disabled python slam.py --config configs/pano/SynPano_meetingroom.yaml --eval
WANDB_MODE=disabled python slam.py --config configs/pano/SynPano_apartment.yaml --eval
WANDB_MODE=disabled python slam.py --config configs/pano/SynPano_washroom.yaml --eval
WANDB_MODE=disabled python slam.py --config configs/pano/SynPano_jodo.yaml --eval
```

> **Note:**
> - If you run custom scripts against an in-place build (Option A), prepend `PYTHONPATH=submodules/odgs-gaussian-rasterization:submodules/simple-knn:.`.
> - For masked sequences such as PALVIO (`Dataset.mask_path` set), `v2` uses fast CUDA tracking while backend mapping automatically falls back to the masked PyTorch path.
> - Offline rendering metrics can be evaluated with `tools/eval_panoramic_rendering_metrics.py` using `<results/.../trajectory_all_frames.txt>` and `<results/.../point_cloud/final/point_cloud.ply>` (see `../v1/README.md` for the CLI template).

### Optional Runtime Presets & Overrides

All v2 settings are automatically selected from `Dataset.width` and `Training.mapping_itr_num`, and remain individually overridable via environment variables:

| Environment Variable | Default (`width < 2048`) | Default (`width >= 2048`, 4K) | Description |
|---|---|---|---|
| `PANOGS_4K_REALTIME` | — | `hq` (`fast` / `ultra`) | Optional 4K speed/quality preset (`ultra` enables tile subsampling `0.60` & `8` steady KF iters) |
| `PANOGS_FAST_ENGINE` | `1` | `1` | Set to `0` to fall back to the stock PyTorch/CUDA path |
| `PANOGS_DEPTH_MODE` | `geo_init` | `geo_init` | Depth initialization (`geo_init` pure geometry / `none` sphere / `bifuse_fp32`) |
| `PANOGS_INIT_PRUNE_COVIZ` | `1` | `1` | Prune occluded Frame-0 ghost-shell points right after initialization |
| `PANOGS_LOCAL_OCC_PRUNE` | `1` | `1` | Guarded local recent-window occluded-point pruning during SLAM |
| `PANOGS_SURFEL_REG` | `1` | `1` | Online anti-needle surfel scale regularization (`PANOGS_MAX_ELONG=2.2`, `PANOGS_MAX_FLAT=6.0`) |
| `PANOGS_RANDOM_BG_MAP` | `1` | `1` | Random background compositing during mapping to suppress floaters |
| `PANOGS_MIN_OPACITY` | `0.25` | `0.25` | Opacity pruning floor during densification |
| `PANOGS_POST_REFINE` | `0` | `0` | Optional ~5 s hole-seeded surfel refinement (also enabled via `--refine`) |
| `PANOGS_STEADY_KF_ITERS` | `25` | `10` (`8` in `ultra`) | Mapping iterations per steady-state keyframe |
| `PANOGS_BACKEND_IDLE_MAX` | `0` | `0` | Max idle mapping iterations between keyframes |
| `PANOGS_MAP_SCALE_DIV` | `1` | `2` | Spatial downscale factor for steady-state mapping |
| `PANOGS_MAX_ANISO` | `2.0` | `2.0` | Volume-preserving log-scale anisotropy bound (`<= 1.0` disables) |
| `PANOGS_SCALING_LR_SCALE` | `0.50` | `1.0` | Scaling learning-rate multiplier matched to per-KF mapping budget |
| `PANOGS_NONKF_PROP` | `sim3_bridge` | `sim3_bridge` | Online non-KF BA pose propagation (`none` / `ref_se3` / `se3_bridge` / `sim3_bridge`) |

---

## Experiments: PanoGS-SLAM v2 vs. v1

All `v1` and `v2` results below are evaluated under the same settings on a single NVIDIA RTX 4090 GPU (zero manual environment flags for `v2` at `960×480`; explicit `PANOGS_DEPTH_MODE=bifuse_fp32` preset for the 4K comparison in Table 2). Minor differences from the numbers reported in the paper are due to the change in experimental platform.

### 1. SynPano Benchmark at 960×480 (5-Scene Mean, Online Map without Post-Refine)

`v2` runs with **zero BiFuse weights** (`PANOGS_DEPTH_MODE=geo_init`), zero manual environment flags, and no post-SLAM refinement:

| Dataset | Ver. | Time [s] ↓ | Total FPS ↑ | KF ATE [mm] ↓ | Full ATE [mm] ↓ | Viewport (PSNR↑ / SSIM↑ / LPIPS↓) | Full-ERP (PSNR↑ / SSIM↑ / LPIPS↓) | Gaussians |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **SynPano Mean (5 scenes)** | v1 | 256.2 | —* | 5.77 | 20.78 | 31.36 / 0.926 / 0.181 | 29.33 / 0.864 / 0.266 | 96,117 |
| **SynPano Mean (5 scenes)** | **v2** | **13.19** (`19.4×`) | **31.02** | **4.58** (`-21%`) | **5.49** (`-74%`) | **32.50 / 0.943 / 0.124** | **30.75 / 0.894 / 0.193** | **89,717** (`-6.7%`) |

*\*`v1` mean steady-state FPS is `2.01` across the 5 SynPano scenes (`256.2 s` mean total wall-clock time).*

Per-scene `v2` breakdown (`960×480`, online final map, zero manual flags):

| Scene | Time [s] ↓ | Total FPS ↑ | KF / Full ATE [mm] ↓ | Viewport (PSNR↑ / SSIM↑ / LPIPS↓) | Full-ERP (PSNR↑ / SSIM↑ / LPIPS↓) | Gaussians |
|---|---:|---:|---:|---:|---:|---:|
| `livingroom` | 9.22 | 21.26 | 1.54 / 2.42 | 37.50 / 0.978 / 0.062 | 32.29 / 0.912 / 0.139 | 102,822 |
| `meetingroom` | 14.60 | 34.19 | 7.11 / 9.05 | 24.62 / 0.878 / 0.211 | 25.95 / 0.836 / 0.319 | 61,185 |
| `apartment` | 10.05 | 21.59 | 3.18 / 4.03 | 32.16 / 0.950 / 0.116 | 31.07 / 0.888 / 0.162 | 112,792 |
| `washroom` | 10.05 | 54.84 | 5.46 / 4.78 | 37.77 / 0.974 / 0.093 | 33.96 / 0.944 / 0.148 | 32,702 |
| `jodo` | 22.01 | 23.21 | 5.60 / 7.19 | 30.48 / 0.934 / 0.137 | 30.49 / 0.891 / 0.198 | 139,085 |

### 2. 4K (`4096×2048`, `pcd_ds=64`) Real-Time Panoramic SLAM

Evaluated with the 4K pyramid preset (`PANOGS_DEPTH_MODE=bifuse_fp32` baseline release preset; `example`, 80 frames @ `4096×2048`):

| Scene (4096×2048) | Ver. | Total Time [s] ↓ | Total FPS ↑ | Steady FPS ↑ | P50 Latency [ms] ↓ | KF / Full ATE [mm] ↓ | Full-ERP (PSNR↑ / SSIM↑ / LPIPS↓) | Gaussians |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `example` (80f) | v1 | 506.42 | 0.16 | 0.28 | 4048.6 | 8.41 / 58.17 | 26.74 / 0.830 / 0.368 | 160,718 |
| `example` (80f) | **v2** | **11.55** (`43.8×`) | **6.93** | **34.89** (`126.4×`) | **20.62** (`196.3×`) | **4.61 / 4.54** (`-92%`) | **27.18** / **0.849** / **0.365** | **61,313** |

All 5 full SynPano scenes at `4096×2048` (same `PANOGS_DEPTH_MODE=bifuse_fp32` 4K preset; set `width: 4096`, `height: 2048`, `pcd_downsample: 64`, `pcd_downsample_init: 64` as in `configs/pano/example_4k.yaml`):

| Scene (Frames) | Total Time [s] ↓ | Total FPS ↑ | Steady FPS ↑ | P50 Latency [ms] ↓ | KF / Full ATE [mm] ↓ | Viewport PSNR ↑ | Full-ERP (PSNR↑ / SSIM↑ / LPIPS↓) | Gaussians |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `livingroom` (196) | 17.45 | 11.23 | **29.85** | 23.71 | 3.96 / 9.62 | 32.03 | 29.92 / 0.893 / 0.196 | 128,479 |
| `meetingroom` (499) | 26.59 | 18.77 | **28.14** | 24.96 | 12.80 / 14.13 | 22.73 | 24.73 / 0.826 / 0.413 | 90,523 |
| `apartment` (217) | 18.30 | 11.86 | **29.21** | 24.22 | 3.77 / 16.03 | 27.01 | 27.69 / 0.850 / 0.265 | 115,714 |
| `washroom` (551) | 21.98 | 25.07 | **40.00** | 19.16 | 8.71 / 8.10 | 34.54 | 31.53 / 0.918 / 0.255 | 153,608 |
| `jodo` (511) | 28.16 | 18.15 | **29.45** | 24.71 | 17.56 / 17.79 | 24.73 | 26.40 / 0.846 / 0.321 | 115,676 |
| **SynPano 4K Mean** | **22.50** | **17.01** | **31.33** | **23.35** | **9.36 / 13.13** | **28.21** | **28.05 / 0.867 / 0.290** | **120,800** |
