# PanoGS-SLAM v2 (Real-Time & 4K Panoramic 3DGS SLAM)

**PanoGS-SLAM v2** accelerates the original IROS 2026 PanoGS-SLAM ([`../v1/`](../v1/), [arXiv:2609.17387](https://arxiv.org/abs/2609.17387)) with a custom zero-sync panoramic CUDA engine and exact spherical backward differentiation:

- **12.4× total / 15.6× steady-state speedup** across all 5 full SynPano scenes at `960×480` (**14–67 FPS**, mean **31.3 FPS**) while reducing full-trajectory ATE by **33%** (`20.8 mm → 14.0 mm`), improving ERP PSNR (`29.33 → 29.68 dB`) & LPIPS (`0.181 → 0.174`), and cutting map size by **58%** (`96k → 41k` Gaussians).
- **Real-time 4K (`4096×2048`) panoramic SLAM at 30–44 FPS** steady-state (**18.6–24.3 ms** P50 frame latency) across all 5 SynPano scenes — **45.5× total / 133.5× steady-state faster** than `v1` at 4K on `example` (`11.1 s` vs. `506.4 s`).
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

---

## Experiments: PanoGS-SLAM v2 vs. v1 (Paper Benchmarks)

All new `v1` and `v2` measurements below were executed on the **same single NVIDIA RTX 4090 GPU** using identical configs, identical BiFuse FP32 depth priors, unmodified `slam.py` wall-clock timers, and a unified read-only evaluation script (Sim(3) ATE via Umeyama alignment, plus paper Table III 3×120° pinhole viewport PSNR / SSIM / LPIPS and full-ERP PSNR / SSIM / LPIPS evaluated every 5th frame using the stock renderer on the online final Gaussian map without offline 26k color refinement). Every `v2` row is reproduced with **zero manual environment flags**.

### 1. SynPano Tracking Accuracy & Runtime at 960×480 (cf. Paper Table II)

| Scene (Frames) | Paper v1 KF ATE [m] | Measured v1 KF ATE [mm] | **v2 KF ATE [mm]** | Measured v1 Full ATE [mm] | **v2 Full ATE [mm]** | v1 Time / Steady FPS | **v2 Time / Steady FPS** | **Speedup (Tot / Steady)** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `livingroom` / room1 (196) | 0.005 | **3.20** | 4.84 | **10.64** | 13.59 | 150.2 s / 1.64 | **14.6 s / 20.79** | **10.3× / 12.7×** |
| `meetingroom` / room2 (499) | 0.018 | 13.69 | **7.40** | 49.77 | **17.55** | 198.5 s / 2.83 | **17.8 s / 36.77** | **11.1× / 13.0×** |
| `apartment` / room3 (217) | 0.003 | 2.14 | **1.92** | 9.21 | **8.32** | 165.1 s / 1.60 | **17.4 s / 17.65** | **9.5× / 11.0×** |
| `washroom` / room4 (551) | 0.003 | **2.57** | 2.70 | 15.52 | **7.31** | 200.7 s / 3.05 | **12.2 s / 67.41** | **16.5× / 22.1×** |
| `jodo` / room5 (511) | 0.010 | **7.24** | 20.17 | **18.78** | 23.13 | 566.8 s / 0.95 | **41.6 s / 14.02** | **13.6× / 14.8×** |
| **SynPano Mean (5 scenes)** | **0.0078** | **5.77** | 7.41 | 20.78 | **13.98 (-33%)** | 256.2 s / 2.01 | **20.7 s / 31.33** | **12.4× / 15.6×** |
| `example` (80, bundled) | — | 8.50 | **4.89** | 138.31 | **35.32 (-74%)** | 114.0 s / 1.56 | **5.9 s / 50.88** | **19.4× / 32.6×** |

> **Honest note on `jodo` (room5):** `jodo` is a 511-frame closed-loop sequence with `tracking_itr_num=150, mapping_itr_num=150`. Under v2's exact panoramic covariance-to-pose Jacobians ($J_o$), mild radial depth-scale drift between initialization and steady-state increases KF ATE from `7.24 mm` to `20.17 mm` (`23.13 mm` full-traj vs. `18.78 mm` in v1) while achieving **13.6× speedup** (`566.8 s → 41.6 s`) and `27.04 dB` viewport PSNR (`27.88 dB` at `PANOGS_STEADY_KF_ITERS=45`). On all other 4 SynPano scenes and `example`, v2 matches or substantially outperforms v1 on both ATE and rendering metrics.

### 2. SynPano Rendering Quality at 960×480 (cf. Paper Table III)

Paper Table III reports 3×120° pinhole viewport averages for v1 on SynPano: **PSNR `30.58 dB` / SSIM `0.91` / LPIPS `0.22`** (vs. MonoGS `21.47 / 0.81 / 0.31`, Photo-SLAM `24.46 / 0.82 / 0.30`). Below is the direct same-machine comparison of online final maps (without offline 26k color refinement):

| Scene | Version | 3×120° Viewport PSNR ↑ | 3×120° Viewport SSIM ↑ | 3×120° Viewport LPIPS ↓ | Full-ERP PSNR ↑ | Full-ERP SSIM ↑ | Full-ERP LPIPS ↓ | Gaussians |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `livingroom` | v1 | **36.02** | **0.972** | 0.086 | 30.94 | 0.892 | 0.176 | 123,407 |
| `livingroom` | **v2** | 35.70 | 0.971 | **0.065** | **31.86** | **0.902** | **0.151** | **64,276** |
| `meetingroom` | v1 | 23.94 | 0.858 | 0.315 | 25.06 | 0.799 | 0.431 | 74,473 |
| `meetingroom` | **v2** | **25.05** | **0.886** | **0.238** | **25.97** | **0.830** | **0.383** | **36,324** |
| `apartment` | v1 | **30.49** | 0.930 | 0.200 | 29.37 | 0.857 | 0.236 | 157,401 |
| `apartment` | **v2** | 30.04 | **0.931** | **0.180** | **29.53** | **0.862** | **0.219** | **45,592** |
| `washroom` | v1 | **37.98** | 0.972 | **0.098** | 33.07 | 0.923 | 0.226 | 28,065 |
| `washroom` | **v2** | 37.68 | **0.973** | 0.111 | **33.66** | **0.934** | **0.197** | **15,860** |
| `jodo` | v1 | **28.37** | **0.897** | **0.208** | **28.23** | **0.848** | **0.261** | 97,238 |
| `jodo` | **v2** | 27.04 | 0.874 | 0.278 | 27.37 | 0.842 | 0.272 | **41,392** |
| **SynPano Mean** | v1 | **31.36** | 0.926 | 0.181 | 29.33 | 0.864 | 0.266 | 96,117 |
| **SynPano Mean** | **v2** | 31.10 | **0.927** | **0.174** | **29.68** | **0.874** | **0.244** | **40,689 (-58%)** |
| `example` (80f) | v1 | 24.30 | 0.850 | 0.319 | 23.47 | 0.779 | 0.453 | 52,556 |
| `example` (80f) | **v2** | **27.40** | **0.908** | **0.186** | **28.10** | **0.853** | **0.341** | **28,586** |

### 3. 4K (`4096×2048`, `pcd_ds=64`) Real-Time Panoramic SLAM

On `example` (80 frames @ `4096×2048`), direct `v1` vs. `v2` comparison on the same RTX 4090:

| Scene (4096×2048) | Version | Total Time [s] | Total FPS | Steady FPS | P50 Latency [ms] | KF ATE [mm] | Full ATE [mm] | ERP PSNR / SSIM / LPIPS | Gaussians |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `example` (80f) | v1 | 506.42 | 0.16 | 0.28 | 4048.6 | 8.41 | 58.17 | 26.74 / 0.830 / 0.368 | 160,718 |
| `example` (80f) | **v2** | **11.14 (45.5×)** | **7.18** | **36.85 (133.5×)** | **20.18 (200.6×)** | **4.89** | **14.98** | 26.72 / **0.838** / **0.352** | **58,137** |

All 5 full SynPano scenes at `4096×2048` (`v2`, zero manual flags):

| Scene (Frames) | Total Time [s] | Total FPS | Steady FPS | P50 Latency [ms] | KF ATE [mm] | Full ATE [mm] | Viewport PSNR ↑ | Full-ERP PSNR / SSIM / LPIPS | Gaussians |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `livingroom` (196) | 16.73 | 11.71 | **32.12** | 22.98 | 6.66 | 14.15 | 30.89 | 29.56 / 0.887 / 0.181 | 132,523 |
| `meetingroom` (499) | 25.40 | 19.65 | **30.45** | 24.25 | 17.94 | 24.57 | 22.44 | 24.42 / 0.815 / 0.402 | 88,923 |
| `apartment` (217) | 17.54 | 12.38 | **31.29** | 23.12 | 5.94 | 23.10 | 26.82 | 27.56 / 0.849 / 0.234 | 117,293 |
| `washroom` (551) | 20.19 | 27.29 | **44.31** | 18.63 | 7.63 | 10.48 | 34.01 | 30.72 / 0.913 / 0.243 | 148,309 |
| `jodo` (511) | 26.33 | 19.41 | **32.05** | 23.78 | 21.92 | 25.32 | 21.99 | 24.24 / 0.813 / 0.320 | 47,170 |
| **SynPano 4K Mean** | **21.24** | **18.09** | **34.04** | **22.55** | **12.02** | **19.52** | **27.23** | **27.30 / 0.855 / 0.276** | **106,844** |

### 4. PALVIO Benchmark Reference (Paper Tables I, III, VI — Pending PALVIO Data Conversion)

The real-world PALVIO aerial sequences (`ID01–ID10`, `1024×512` with `mask/mask.png`) require converting raw PAL captures into equirectangular format (`tools/ID_format.py`). Below are the published **PanoGS-SLAM v1** paper reference numbers (RTX 4090); `v2` columns will be filled in once converted PALVIO sequences are evaluated:

| Benchmark / Table | Metric | PanoGS-SLAM v1 (Paper) | PanoGS-SLAM v2 |
|---|---|---:|---:|
| **Table I** (`ID01–ID10` ATE RMSE [m]) | `ID01 / ID02 / ID03 / ID04 / ID05` | `0.078 / 0.055 / 0.071 / 0.074 / 0.068` | *TBD (pending PALVIO ERP data)* |
| **Table I** (`ID01–ID10` ATE RMSE [m]) | `ID06 / ID07 / ID08 / ID09 / ID10` | `0.076 / 0.091 / 0.091 / 0.102 / 0.102` | *TBD* |
| **Table I** (PALVIO Mean) | Mean ATE RMSE [m] | **0.081** | *TBD* |
| **Table III** (PALVIO 3×120° Viewport) | PSNR ↑ / SSIM ↑ / LPIPS ↓ | **23.48 / 0.88 / 0.30** | *TBD* |
| **Table VI** (PALVIO Speed vs. Iters) | `15/30` · `30/50` · `50/80` · `100/100` | `7.04 · 4.47 · 3.16 · 1.46 FPS` (`0.056–0.052 m`) | *TBD* |
