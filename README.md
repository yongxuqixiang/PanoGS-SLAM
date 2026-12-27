<p align="center">
  <h1 align="center">PanoGS-SLAM</h1>

  <p align="center">
    <a href="https://yongxuqixiang.github.io/yongqi/"><strong>Yongqi Mao</strong></a>,
    Hao Shi,
    Yufan Zhang,
    Zhonghua Yi,
    Xiangfei Guo,
    Kaiwei Wang
  </p>

  <p align="center">
    <strong>IROS 2026</strong> &nbsp;|&nbsp;
    <a href="https://doi.org/10.1109/IROS61738.2026.11777007">Paper (IEEE Xplore)</a> &nbsp;|&nbsp;
    <a href="https://arxiv.org/abs/2609.17387">arXiv</a>
  </p>

</p>

https://github.com/user-attachments/assets/c9a58b97-0ae1-4cf7-a70d-96b524f3628c

---

**PanoGS-SLAM** is a real-time SLAM system that reconstructs scenes with 3D Gaussian Splatting from **360° panoramic images**. It is the first panoramic dense SLAM system built on 3D Gaussian Splatting, performing differentiable rendering and pose optimization directly in the spherical domain.

## News

- **[2026.12]** 🚀 **PanoGS-SLAM v2** is released! Coexisting alongside `v1/` in this repository, `v2/` introduces a zero-sync panoramic CUDA-Graph tracking & fused multi-view mapping engine, **pure-geometry panoramic two-view initialization (`GeoInit`, no BiFuse weights required by default)**, online anti-needle surfel regularization + ghost-shell pruning, optional 5 s hole-seeded refinement (`--refine`), and online `Sim(3)` non-keyframe pose propagation — delivering **19.4× total speedup** at 960×480 (**21–55 FPS**, mean **31.0 FPS**, **lower KF & Full ATE and higher PSNR/SSIM/LPIPS than `v1`**) and **28–40 FPS real-time 4K (`4096×2048`)** panoramic SLAM. See [`v2/README.md`](v2/README.md) for details and benchmarks.
- **[2026]** 🎉 **PanoGS-SLAM** has been accepted to **IROS 2026**! The published proceedings paper is now available on [IEEE Xplore](https://doi.org/10.1109/IROS61738.2026.11777007) (`pp. 6705–6712`) and [arXiv](https://arxiv.org/abs/2609.17387).

## Repository Structure (`v1` & `v2`)

This repository hosts both the original IROS 2026 implementation (**`v1/`**) and the accelerated real-time / 4K engine (**`v2/`**) side by side, sharing the bundled example dataset (`datasets/example/`) and media assets:

| Version | Directory | Description | Guide & Benchmarks |
|---|---|---|---|
| **v1 (Original Paper)** | [`v1/`](v1/) | Original IROS 2026 PanoGS-SLAM implementation (with minimal CUDA 12/13 & Python compatibility fixes). | [`v1/README.md`](v1/README.md) |
| **v2 (Real-Time / 4K)** | [`v2/`](v2/) | Zero-dependency pure-geometry init (`GeoInit`), surfel reg + ghost-shell pruning, CUDA-Graph tracking & fused multi-view mapping: **19.4× faster** at 960×480 (**21–55 FPS**, beating `v1` on ATE & quality) and **28–40 FPS real-time at 4K (4096×2048)** with zero manual flags. | [`v2/README.md`](v2/README.md) |

```text
PanoGS-SLAM/
├── v1/                 # Original PanoGS-SLAM (IROS 2026)
├── v2/                 # Accelerated PanoGS-SLAM v2 (960p & 4K real-time)
├── datasets/example/   # Shared bundled example sequence (80 frames @ 960x480)
├── media/              # Shared demo & teaser media
├── BiFuse_Pretrained.pkl  # (Required for v1/ only; optional for v2/ via PANOGS_DEPTH_MODE=bifuse_fp32)
├── Dependencies.md
└── LICENSE
```

> **Tip:** Both `v1/` and `v2/` automatically look for `datasets/...` and `BiFuse_Pretrained.pkl` in their own directory first and then in the repository root (`../`). `v2/` defaults to zero-dependency pure-geometry initialization (`GeoInit`) and runs out of the box without downloading `BiFuse_Pretrained.pkl`.

---

## Using `v1` (Original Paper Implementation)

See [`v1/README.md`](v1/README.md) for standalone instructions.

```bash
# 1. Create environment (or reuse an existing PyTorch + CUDA environment)
cd v1
conda env create -f environment.yml
conda activate panogs

# 2. Build CUDA extensions for v1
pip install --no-build-isolation submodules/odgs-gaussian-rasterization
pip install --no-build-isolation submodules/simple-knn

# 3. Download BiFuse_Pretrained.pkl (~1 GB) from https://github.com/yuhsuanyeh/BiFuse
#    and place it in the repository root (or inside v1/)

# 4. Run on the bundled example sequence
python slam.py --config configs/pano/example.yaml          # GUI
python slam.py --config configs/pano/example.yaml --eval   # Headless evaluation
```

## Using `v2` (Real-Time & 4K Accelerated Engine)

See [`v2/README.md`](v2/README.md) for architecture highlights, 4K presets, and full **v2 vs. v1** benchmarks on the PanoGS-SLAM paper datasets.

> **Important:** `v1` and `v2` both provide the `odgs_gaussian_rasterization` CUDA extension (`v2` adds fused tracking/mapping kernels and exact panoramic backward fixes). Install `v2`'s extensions inside a separate conda environment (or build in-place via `setup.py build_ext --inplace` in each directory) so `v1` and `v2` do not overwrite each other's compiled `.so`.

```bash
cd v2
# Build CUDA extensions in-place (cleanest when keeping v1 and v2 in the same conda env)
(cd submodules/odgs-gaussian-rasterization && python setup.py build_ext --inplace)
(cd submodules/simple-knn && python setup.py build_ext --inplace)

# Run on the bundled example or any SynPano scene (no BiFuse weights required; auto-configures for 960p and 4K)
python slam.py --config configs/pano/example.yaml
python slam.py --config configs/pano/SynPano_livingroom.yaml --eval
python slam.py --config configs/pano/SynPano_livingroom.yaml --refine   # optional ~5 s hole-seeded surfel refinement
```

> Note: `--eval` enables [Weights & Biases](https://wandb.ai/) logging. If you do not have a wandb account, run with `WANDB_MODE=disabled` to skip it.

---

## Data Preparation

### Benchmarks

PanoGS-SLAM is evaluated on two panoramic benchmarks:

- **[SynPano](https://github.com/guoxf304/SynPano-Dataset)** — synthetic indoor rooms rendered as 360°×180° equirectangular panoramas (native ERP format).
- **[PALVIO](https://github.com/flysoaryun/LF-VIO)** — real aerial sequences from a panoramic annular lens (PAL) camera (360°×[40°,120°] FoV). PALVIO sequences need to be converted from native PAL frames to equirectangular panoramas first; `tools/format.py` and `tools/ID_format.py` show the expected JSON formats for the converted data.

### Image resolution

Images are resized by the loader to the `width` / `height` specified in the config, so both full-resolution and pre-downscaled folders work out of the box:

| Benchmark | Native resolution | Paper config resolution (`v1` & `v2`) | High-res real-time (`v2`) |
|---|---|---|---|
| SynPano | 1920 × 960 | **960 × 480** (`images_small/` or `images/`) | **4096 × 2048** (28–40 FPS) |
| PALVIO | 1024 × 512 | **1024 × 512** (native) | — |

### Expected layout

Place datasets under the repository root `datasets/` (both `v1/` and `v2/` discover `../datasets/` automatically):

```text
datasets/<scene>/
├── data_extrinsics_sorted.json    # camera extrinsics (rotation + center)
├── data_views_sorted.json         # view list (filename + pose id)
├── groundtruth.txt                # (optional) GT trajectory for ATE, TUM-like
└── images/                        # equirectangular RGB frames
```

`Dataset.mask_path` optionally masks out invalid pixels — it is **required for PALVIO** (the PAL camera has ~25% blind-zone pixels; use the bundled `mask/mask.png`). `tools/generate_border_mask.py` can generate masks for other cameras.

Classic benchmark datasets (TUM / Replica / EuRoC) are still supported via the scripts in `scripts/`.

---

## Acknowledgements

PanoGS-SLAM is based on the following open-source projects. Please follow their licenses (also see [Dependencies.md](Dependencies.md)):

- [MonoGS](https://github.com/muskie82/MonoGS) — the base real-time monocular Gaussian Splatting SLAM system.
- [3D Gaussian Splatting](https://github.com/graphdeco-inria/gaussian-splatting) — Gaussian splatting rasterizer and scene representation (non-commercial license).
- [ODGS](https://github.com/esw0116/odgs) — omnidirectional Gaussian rasterizer adapted for panoramic splatting.
- [BiFuse](https://github.com/yuhsuanyeh/BiFuse) — monocular 360° depth estimation.
- [GaussianSplattingViewer](https://github.com/limacv/GaussianSplattingViewer) — the OpenGL viewer used by the GUI.

## Citation

If you find PanoGS-SLAM useful in your research, please cite:

```bibtex
@inproceedings{mao2026panogsslam,
  author    = {Mao, Yongqi and Shi, Hao and Zhang, Yufan and Yi, Zhonghua and Guo, Xiangfei and Wang, Kaiwei},
  booktitle = {2026 IEEE/RSJ International Conference on Intelligent Robots and Systems (IROS)},
  title     = {PanoGS-SLAM: Panoramic 3D Gaussian Splatting SLAM},
  year      = {2026},
  pages     = {6705-6712},
  publisher = {IEEE},
  doi       = {10.1109/IROS61738.2026.11777007}
}
```

## License

The code derived from 3D Gaussian Splatting is licensed for **non-commercial, research purposes only** (see `v1/gaussian_splatting/LICENSE.md`, `v2/gaussian_splatting/LICENSE.md`, and [Dependencies.md](Dependencies.md)). Other components follow their respective licenses.
