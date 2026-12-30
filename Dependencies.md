## List of Known Dependencies
### PanoGS-SLAM

In this document we list all third-party code included in PanoGS-SLAM and upstream projects upon which this repository is built.

##### Base SLAM Architecture: MonoGS
MonoGS (CVPR 2024 Highlight, *"Gaussian Splatting SLAM"*) provides the base monocular 3D Gaussian Splatting SLAM architecture. Please follow the non-commercial research license of MonoGS.

- URL: https://github.com/muskie82/MonoGS
- License URL: https://github.com/muskie82/MonoGS/blob/main/LICENSE.md

##### Code in `v1/gaussian_splatting/` and `v2/gaussian_splatting/`
Please follow the non-commercial research license of 3D Gaussian Splatting.

- License URL: https://github.com/graphdeco-inria/gaussian-splatting/blob/main/LICENSE.md
- Bundled copy: `v1/gaussian_splatting/LICENSE.md`, `v2/gaussian_splatting/LICENSE.md`

##### Omnidirectional Rasterizer (`v1/submodules/odgs-gaussian-rasterization/` and `v2/submodules/odgs-gaussian-rasterization/`)
Derived from ODGS (Omnidirectional Gaussian Splatting) and 3D Gaussian Splatting.

- URL: https://github.com/esw0116/odgs
- Bundled license: `v1/submodules/odgs-gaussian-rasterization/LICENSE.md`, `v2/submodules/odgs-gaussian-rasterization/LICENSE.md`

##### Simple-KNN (`v1/submodules/simple-knn/` and `v2/submodules/simple-knn/`)
Derived from 3D Gaussian Splatting / MonoGS.

- Bundled license: `v1/submodules/simple-knn/LICENSE.md`, `v2/submodules/simple-knn/LICENSE.md`

##### BiFuse (`v1/BiFuse/` and `v2/BiFuse/`)
Please follow the MIT license of BiFuse.

- URL: https://github.com/yuhsuanyeh/BiFuse
- Bundled license: `v1/BiFuse/LICENSE`, `v2/BiFuse/LICENSE`

##### OpenGL Viewer (`v1/gui/gl_render/` and `v2/gui/gl_render/`)
Please follow the license of Tiny Gaussian Splatting Viewer.

- License URL: https://github.com/limacv/GaussianSplattingViewer/blob/main/LICENSE

##### Bundled Example Sequence (`datasets/example/`)
Derived from the SynPano *meetingroom* sequence (first 80 frames, resized to 960×480 with generated sorted pose JSON files).

- Source URL: https://github.com/guoxf304/SynPano-Dataset
- License: CC BY-NC-SA 4.0 (https://creativecommons.org/licenses/by-nc-sa/4.0/)
