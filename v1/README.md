# PanoGS-SLAM v1 (Original IROS 2026 Implementation)

This directory contains the original **PanoGS-SLAM** implementation corresponding to our IROS 2026 paper ([IEEE Xplore](https://doi.org/10.1109/IROS61738.2026.11777007), [arXiv:2609.17387](https://arxiv.org/abs/2609.17387)), with minimal non-algorithmic compatibility fixes for modern CUDA 12/13, NumPy ≥ 1.24, headless execution, and `evo`.

For the accelerated real-time / 4K version and v2 vs. v1 benchmarks, see [`../v2/README.md`](../v2/README.md).

## Installation

```bash
cd v1

# 1. Create the conda environment
conda env create -f environment.yml
conda activate panogs

# 2. Build the CUDA extensions
#    Option A: install into the active environment
pip install --no-build-isolation submodules/odgs-gaussian-rasterization
pip install --no-build-isolation submodules/simple-knn

#    Option B: build in-place (recommended if keeping v1 and v2 in the same conda env)
(cd submodules/odgs-gaussian-rasterization && python setup.py build_ext --inplace)
(cd submodules/simple-knn && python setup.py build_ext --inplace)

# 3. Download BiFuse pretrained weights (~1 GB) from https://github.com/yuhsuanyeh/BiFuse
#    and place BiFuse_Pretrained.pkl in the repository root (../) or in v1/.
```

## Usage

Shared datasets under `../datasets/` (including the bundled `../datasets/example/`) and `../BiFuse_Pretrained.pkl` are discovered automatically.

```bash
cd v1

# Bundled example (80 frames @ 960x480)
python slam.py --config configs/pano/example.yaml
WANDB_MODE=disabled python slam.py --config configs/pano/example.yaml --eval

# SynPano (place SynPano under ../datasets/SynPano/<scene>)
WANDB_MODE=disabled python slam.py --config configs/pano/SynPano_livingroom.yaml --eval
WANDB_MODE=disabled python slam.py --config configs/pano/SynPano_meetingroom.yaml --eval
WANDB_MODE=disabled python slam.py --config configs/pano/SynPano_apartment.yaml --eval
WANDB_MODE=disabled python slam.py --config configs/pano/SynPano_washroom.yaml --eval
WANDB_MODE=disabled python slam.py --config configs/pano/SynPano_jodo.yaml --eval

# PALVIO (edit dataset_path/dataset_path_image in configs/pano/PALVIO.yaml)
WANDB_MODE=disabled python slam.py --config configs/pano/PALVIO.yaml --eval
```

> If you built the CUDA extensions in-place (Option B), prepend `PYTHONPATH=submodules/odgs-gaussian-rasterization:submodules/simple-knn:.` when invoking `python slam.py`.

## Offline Rendering Evaluation

```bash
python tools/eval_panoramic_rendering_metrics.py \
    --traj_file  <results/.../trj_XXXX.json> \
    --ply_file   <results/.../final_after_opt.ply> \
    --image_dir  ../datasets/<scene>/images \
    --output_dir eval_output \
    --use_viewport_psnr
```
