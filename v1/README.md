# PanoGS-SLAM v1 (Original IROS 2026 Implementation)

This directory contains the original **PanoGS-SLAM** implementation corresponding to our IROS 2026 paper ([IEEE Xplore](https://doi.org/10.1109/IROS61738.2026.11777007), [arXiv:2609.17387](https://arxiv.org/abs/2609.17387)), with minimal non-algorithmic compatibility fixes for modern CUDA 12/13, NumPy ≥ 1.24, headless execution, and `evo`.

For the accelerated real-time / 4K version and v2 vs. v1 benchmarks, see [`../v2/README.md`](../v2/README.md).

## Installation

```bash
cd v1

# 1. Create the conda environment (or reuse an existing PyTorch + CUDA environment)
conda env create -f environment.yml
conda activate panogs

#    Ensure PyTorch's CUDA major version matches your local `nvcc --version` (and `g++` is installed).
#    Recent PyPI PyTorch wheels default to CUDA 13; on CUDA 12.x run after activating `panogs`:
#    pip install --force-reinstall torch torchvision --index-url https://download.pytorch.org/whl/cu124

# 2. Build the CUDA extensions
#    Option A: build in-place (recommended if keeping v1 and v2 in the same conda env)
(cd submodules/odgs-gaussian-rasterization && python setup.py build_ext --inplace)
(cd submodules/simple-knn && python setup.py build_ext --inplace)

#    Option B: install into a dedicated v1 conda environment
pip install --no-build-isolation submodules/odgs-gaussian-rasterization
pip install --no-build-isolation submodules/simple-knn

# 3. Download BiFuse pretrained weights (~1 GB) from https://github.com/yuhsuanyeh/BiFuse
#    and place BiFuse_Pretrained.pkl in the repository root (../) or in v1/.
```

## Usage

Shared datasets under `../datasets/` (including the bundled `../datasets/example/`) and `../BiFuse_Pretrained.pkl` are discovered automatically. Both `slam.py` and `tools/eval_panoramic_rendering_metrics.py` automatically prefer locally built in-place CUDA extensions (Option A) when present.

```bash
cd v1

# Bundled example (80 frames @ 960x480; headless by default, set Results.use_gui: true for GUI)
python slam.py --config configs/pano/example.yaml
WANDB_MODE=disabled python slam.py --config configs/pano/example.yaml --eval

# SynPano: first convert official groundtruth.txt into sorted JSON files for each scene
for scene in livingroom meetingroom apartment washroom jodo; do
    python tools/format.py --gt "../datasets/SynPano/$scene/groundtruth.txt" \
        --output-dir "../datasets/SynPano/$scene" --width 1920 --height 960
done

# Run SynPano scenes (place SynPano under ../datasets/SynPano/<scene>)
WANDB_MODE=disabled python slam.py --config configs/pano/SynPano_livingroom.yaml --eval
WANDB_MODE=disabled python slam.py --config configs/pano/SynPano_meetingroom.yaml --eval
WANDB_MODE=disabled python slam.py --config configs/pano/SynPano_apartment.yaml --eval
WANDB_MODE=disabled python slam.py --config configs/pano/SynPano_washroom.yaml --eval
WANDB_MODE=disabled python slam.py --config configs/pano/SynPano_jodo.yaml --eval

# PALVIO (edit dataset_path/dataset_path_image in configs/pano/PALVIO.yaml)
WANDB_MODE=disabled python slam.py --config configs/pano/PALVIO.yaml --eval
```

> If you invoke custom scripts against an in-place build (Option A), prepend `PYTHONPATH=submodules/odgs-gaussian-rasterization:submodules/simple-knn:.`.

## Offline Rendering Evaluation

```bash
# SynPano (960x480, black background, 3x120 deg pinhole viewports)
python tools/eval_panoramic_rendering_metrics.py \
    --traj_file  <results/.../trajectory_all_frames.txt> \
    --ply_file   <results/.../point_cloud/final/point_cloud.ply> \
    --image_dir  ../datasets/SynPano/<scene>/images \
    --output_dir eval_output \
    --width 960 --height 480 --bg_color black \
    --use_viewport_psnr
```

For PALVIO sequences (`1024×512`), pass `--width 1024 --height 512 --mask_file mask/mask.png`.
