<div align="center">

Trustworthy and Efficient Map-Free LiDAR Localization via Scan-Pose Alignment and Flow-Matching
=================

Haoze Chang<sup>1,2</sup> Dunqiang Liu<sup>1,2</sup> Minghang Zhu<sup>1,2</sup> Wen Li<sup>3</sup> 
Sheng Ao<sup>1,2</sup> Siqi Shen<sup>1,2</sup> Chenglu Wen<sup>1,2</sup> Cheng Wang<sup>1,2,*</sup>

<sup>1</sup> Fujian Key Laboratory of Urban Intelligent Sensing and Computing, Xiamen University<br>
<sup>2</sup> Key Laboratory of Multimedia Trusted Perception and Efficient Computing, Ministry of Education of China, Xiamen University<br>
<sup>3</sup> University of Bristol<br>

[![arXiv](https://img.shields.io/badge/arXiv-2612.05240-B31B1B?style=flat-square)](https://arxiv.org/abs/2612.05240)
[![Datasets](https://img.shields.io/badge/Datasets-NCLT%20%7C%20Oxford-6B91C9?style=flat-square)](#-datasets--preprocessing)
[![License](https://img.shields.io/badge/License-Apache--2.0-7EAA92?style=flat-square)](LICENSE)
[![Weights](https://img.shields.io/badge/Weights-Google%20Drive-4285F4?style=flat-square)](https://drive.google.com/drive/u/1/folders/1oEUeej_ZE8GJgOvaW2_z_IK1W1VqC55r)
[![Poster](https://img.shields.io/badge/Poster-PNG-8E6BBE?style=flat-square)](assets/poster.png)

<img src="assets/teaser.png" alt="VeLoc combines flow-matching pose refinement with SPAR scan–pose confidence estimation" width="460">

</div>

## 📌 Overview

> **TL;DR:**
> - **Task:** *"I've been here before, now I'm here again — where am I?"* (map-free 6-DoF LiDAR localization).
> - **Contributions:** (1) **Accelerated inference** via few-step conditional flow-matching pose refinement (**VeLoc**), and (2) **Outlier detection** via scan–pose alignment reliability estimation (**SPAR**).

**VeLoc** estimates the 6-DoF pose of a LiDAR scan without maintaining an explicit reference scan map at inference time. It learns a conditional velocity field for few-step pose refinement, while **SPAR** (*Scan-Pose Alignment Reliability Estimator*) evaluates whether a predicted pose is compatible with the observed scan. ([[arXiv](https://arxiv.org/abs/2612.05240)])


<table>
  <thead>
    <tr>
      <th scope="col" width="50%">VeLoc: flow-matching pose regression</th>
      <th scope="col" width="50%">SPAR: scan–pose alignment reliability</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td align="center" valign="middle">
        <a href="assets/ve_loc_overview.png">
          <img src="assets/ve_loc_overview.png" alt="VeLoc architecture: range projection, feature learning with SOAP, and conditional flow-matching pose regression" width="400">
        </a>
      </td>
      <td align="center" valign="middle">
        <a href="assets/spar.png">
          <img src="assets/spar.png" alt="SPAR architecture with scene and geometry branches, gated fusion, RFF pose encoding, and a pose queue" width="400">
        </a>
      </td>
    </tr>
    <tr>
      <td valign="top">A short LiDAR sequence is projected into five-channel range images. Scan features, time embeddings, and noisy poses condition the velocity network, which refines Gaussian noise into pose estimates through Euler integration. Poses use normalized translation and a quaternion-log rotation representation in a six-dimensional Euclidean space.</td>
      <td valign="top">The scan branch fuses scene features with GeoNet's sparse voxel features. The pose branch encodes candidate poses with RFF capsules and a raw-coordinate encoder. Their learned similarity provides a confidence score for failure detection and outlier rejection; higher scores indicate stronger scan–pose compatibility.</td>
    </tr>
  </tbody>
</table>


## 📊 Results

### VeLoc accuracy–latency trade-off

VeLoc localizes in **12.39 ms on NCLT** and **14.06 ms on Oxford**, compared with 34.29 ms and 26.58 ms for DiffLoc on the same sequences.

<p align="center">
  <a href="assets/ncltres.png"><img src="assets/ncltres.png" alt="NCLT trajectory comparison with translation error, rotation error, and latency for four methods" width="900"></a>
  <br><strong>NCLT</strong> · 2012-02-19
</p>
<p align="center">
  <a href="assets/oxfordres.png"><img src="assets/oxfordres.png" alt="Oxford trajectory comparison with translation error, rotation error, and latency for four methods" width="900"></a>
  <br><strong>Oxford</strong> · 2019-01-18-14-14-42
</p>

Each panel reports translation error (m), rotation error (°), and latency (ms), in that order. The starting frame is marked by a star. The black and red lines represent the ground truth and the predicted paths, respectively. Latency is measured with a batch size of 1 to simulate real-world usage.

### SPAR global retrieval

SPAR ranks candidate poses by their compatibility with the query scan. The Global columns in the paper's place-recognition table correspond to R@1, R@5, and R@10.

<table align="center">
  <thead>
    <tr>
      <th>Dataset</th>
      <th align="right">R@1 (%) ↑</th>
      <th align="right">R@5 (%) ↑</th>
      <th align="right">R@10 (%) ↑</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td>NCLT</td>
      <td align="right">91.11</td>
      <td align="right">97.01</td>
      <td align="right">98.06</td>
    </tr>
    <tr>
      <td>Oxford</td>
      <td align="right">94.74</td>
      <td align="right">95.47</td>
      <td align="right">95.90</td>
    </tr>
  </tbody>
</table>

## ⚙️ Getting Started

### Environment

Install PyTorch and the build tools first.

```bash
python -m pip install torch==2.7.0+cu128 torchvision==0.22.0+cu128 --index-url https://download.pytorch.org/whl/cu128
python -m pip install packaging ninja wheel setuptools
```

Install [MinkowskiEngine](https://github.com/NVIDIA/MinkowskiEngine#installation) with a CUDA toolkit matching PyTorch. On **RTX 5090 (SM120)**, install an SM120-compatible build before the remaining dependencies. Install [PyTorch3D 0.7.8](https://github.com/facebookresearch/pytorch3d/blob/main/INSTALL.md) and the Python packages below.

```bash
python -m pip install \
  accelerate==0.24.0 hydra-core==1.3.2 omegaconf==2.3.0 \
  torchdiffeq==0.2.5 timm==0.9.12 einops==0.8.1 \
  numpy==1.26.4 scipy==1.11.4 open3d==0.18.0 \
  opencv-python==4.10.0.84 h5py==3.14.0 pandas==2.2.0 \
  matplotlib==3.9.4 transforms3d==0.4.1 tensorboardX==2.6.4 \
  tqdm colorama visdom seaborn
```

### Model weights

Place the pretrained VeLoc and DINOv2 weights in `ckpts/`, or set their paths in the dataset YAML. [Download weights on Google Drive](https://drive.google.com/drive/u/1/folders/1oEUeej_ZE8GJgOvaW2_z_IK1W1VqC55r)

<details>
<summary>explanation</summary>

Due to a disk failure, we lost the original weights used in the paper. We retrained a new version for the open-source release of the weights and fixed a queue random init bug. You may notice slight performance differences, which we believe mainly stem from different training pipelines and random seeds. The results are shown below:

<table align="center">
  <thead>
    <tr>
      <th>NCLT · Original</th>
      <th>NCLT · Retrained</th>
      <th>Oxford · Original</th>
      <th>Oxford · Retrained</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td align="center"><a href="assets/ncltold.png"><img src="assets/ncltold.png" alt="NCLT rejection curves for the original checkpoint" width="220"></a></td>
      <td align="center"><a href="assets/ncltretrain.png"><img src="assets/ncltretrain.png" alt="NCLT rejection curves for the retrained checkpoint" width="220"></a></td>
      <td align="center"><a href="assets/oxford_old.png"><img src="assets/oxford_old.png" alt="Oxford rejection curves for the original checkpoint" width="220"></a></td>
      <td align="center"><a href="assets/reproduce_oxford.png"><img src="assets/reproduce_oxford.png" alt="Oxford rejection curves for the retrained checkpoint" width="220"></a></td>
    </tr>
  </tbody>
</table>

**SPAR recall (%)**

<table align="center">
  <thead>
    <tr>
      <th rowspan="2">Dataset</th>
      <th rowspan="2">Checkpoint</th>
      <th colspan="3" align="center">Local ranking</th>
      <th colspan="3" align="center">Global retrieval</th>
    </tr>
    <tr>
      <th align="right">R@1</th>
      <th align="right">R@3</th>
      <th align="right">R@5</th>
      <th align="right">R@1</th>
      <th align="right">R@5</th>
      <th align="right">R@10</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td rowspan="2">NCLT</td>
      <td>Original</td>
      <td align="right">79.70</td>
      <td align="right">96.89</td>
      <td align="right">99.10</td>
      <td align="right">91.11</td>
      <td align="right">97.01</td>
      <td align="right">98.06</td>
    </tr>
    <tr>
      <td>Retrained</td>
      <td align="right">79.25</td>
      <td align="right">96.40</td>
      <td align="right">98.99</td>
      <td align="right">91.29</td>
      <td align="right">95.18</td>
      <td align="right">96.30</td>
    </tr>
    <tr>
      <td rowspan="2">Oxford</td>
      <td>Original</td>
      <td align="right">68.64</td>
      <td align="right">89.75</td>
      <td align="right">95.55</td>
      <td align="right">94.74</td>
      <td align="right">95.47</td>
      <td align="right">95.90</td>
    </tr>
    <tr>
      <td>Retrained (release)</td>
      <td align="right">62.60</td>
      <td align="right">86.12</td>
      <td align="right">92.91</td>
      <td align="right">94.83</td>
      <td align="right">95.01</td>
      <td align="right">95.16</td>
    </tr>
  </tbody>
</table>

In subsequent experiments, we found that the peak margin obtained by perturbing the pose can better reflect the confidence of the pose. The results are shown below. We believe that subsequent use of hierarchical discrimination with different granularities may yield better results, and we leave this for future work.

<table align="center">
  <tbody>
    <tr>
      <td align="center" width="50%"><a href="assets/nclt_peak_sharpness.png"><img src="assets/nclt_peak_sharpness.png" alt="NCLT peak margin confidence results" width="440"></a><br><strong>NCLT</strong></td>
      <td align="center" width="50%"><a href="assets/oxford_peak_sharpness.png"><img src="assets/oxford_peak_sharpness.png" alt="Oxford peak margin confidence results" width="440"></a><br><strong>Oxford</strong></td>
    </tr>
  </tbody>
</table>

</details>

## 🚀 Current script entry points

Run from the repository root. Set `train.dataroot` and the checkpoint paths in the dataset config before running.


```bash
# Train VeLoc
accelerate launch --num_processes 1 --mixed_precision fp16 scripts/train_veloc.py
#=================================================================================

# Train SPAR
accelerate launch --num_processes 1 --mixed_precision no scripts/train_spar.py --config cfgs/nclt.yaml
#=================================================================================

# Evaluate VeLoc
python scripts/test_veloc.py --config cfgs/nclt.yaml sampling_timesteps=4 exp_dir=results/nclt_steps4
python scripts/test_veloc.py --config cfgs/oxford.yaml sampling_timesteps=4 exp_dir=results/oxford_steps4

#=================================================================================
# Evaluate SPAR
PYTHONPATH=. accelerate launch --num_processes 1 --mixed_precision no \
  scripts/test_spar.py --config cfgs/nclt.yaml --out-dir results/spar_nclt 
  
#=================================================================================
# Evaluate VeLoc uncertainty with SPAR
python scripts/test_veloc_uncertainty.py
#The script measures localization error after rejecting low-confidence predictions at rates from 0% to 50%.

#=================================================================================
# Sweep sampling steps
python scripts/run_veloc_sweep.py
# The sweep writes per-run outputs and a `summary.csv`
```

## 🗂️ Datasets & Preprocessing

The code includes loaders and split files for [NCLT](https://robots.engin.umich.edu/nclt/) and [Oxford Radar RobotCar](https://oxford-robotics-institute.github.io/radar-robotcar-dataset/datasets).

The current loaders expect this layout under `train.dataroot`:

```text
data_root/
├── Oxford/
│   └── <sequence>-radar-oxford-10k/
│       ├── velodyne_left/
│       ├── SPVNAS_velodyne_left_plane_segmented/
│       ├── velodyne_left.timestamps
│       └── gps/ins.csv
└── NCLT_seg/
    └── <sequence>/
        ├── velodyne_left/
        ├── SPVNAS_velodyne_left_plane_segmented/
        └── groundtruth_<sequence>.csv
```

Split lists are stored in `datasets/{oxford,nclt}_{train,valid}_split.txt`; commented entries are excluded. Oxford calibration files are in `datasets/robotcar_sdk/extrinsics/`. The loaders cache interpolated timestamps and poses in per-sequence `velodyne_left_False.h5` files.

1. **Prepare raw scans and poses.** [preprocess/nclt_precess.py](preprocess/nclt_precess.py) converts NCLT's `velodyne_sync` binaries to float32 `(x, y, z, intensity)` scans. Organize the converted scans as shown above.
2. **Generate static-object masks.** [preprocess/data_prepare.py](preprocess/data_prepare.py) uses [SPVNAS](https://github.com/mit-han-lab/spvnas) and its external `model_zoo` / TorchSparse dependencies. It produces five-column `(x, y, z, intensity, static_mask)` files for SOAP supervision. See [DiffLoc](https://github.com/liw95/DiffLoc) and the [OpenPCSeg installation guide](https://github.com/PJLab-ADG/OpenPCSeg/blob/master/docs/INSTALL.md) for the upstream segmentation setup. Pretrained segmentation weights must be obtained separately.
3. **Match the loader's input format.** NCLT reads segmented five-column scans for training and four-column scans for evaluation. The current Oxford loader reads five-column files from the segmented directory in both modes, discarding the mask during evaluation.
4. **Pose normalization.** Statistics are stored per project in `datasets/NCLT_seg_pose_stats.txt` and `datasets/Oxford_pose_stats.txt`. Training writes to these local files; evaluation reuses them without changing the shared dataset directory.

The supplied configurations use three-frame clips with a two-frame stride, range-image resolution `32 × 512`, and voxel sizes of `0.5 m` for NCLT and `0.25 m` for Oxford.



## 📝 Citation

If you find this work useful, please cite:

```bibtex
@inproceedings{chang2026veloc,
  title     = {Trustworthy and Efficient Map-Free LiDAR Localization via Scan-Pose Alignment and Flow-Matching},
  author    = {Chang, Haoze and Liu, Dunqiang and Zhu, Minghang and Li, Wen and Ao, Sheng and Shen, Siqi and Wen, Chenglu and Wang, Cheng},
  booktitle = {Advances in Neural Information Processing Systems},
  year      = {2026}
}
```
Our prior work **[DiffLoc: Diffusion Model for Outdoor LiDAR Localization](https://github.com/liw95/DiffLoc)** explores diffusion-based LiDAR localization and provides the foundation for VeLoc's feature-learning pipeline. If your research builds on DiffLoc, please cite:

```bibtex
@inproceedings{li2024diffloc,
  title     = {DiffLoc: Diffusion Model for Outdoor LiDAR Localization},
  author    = {Li, Wen and Yang, Yuyang and Yu, Shangshu and Hu, Guosheng and Wen, Chenglu and Cheng, Ming and Wang, Cheng},
  booktitle = {Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition},
  pages     = {15045--15054},
  year      = {2024}
}
```
If your research also explores efficient uncertainty estimation for autonomous driving perception, you may find our related work useful: **[Efficient Collaborative Perception With Integrated Uncertainty Estimation via Evidence Regression](https://doi.org/10.1109/TITS.2025.3587766)**.

```bibtex
@article{li2025efficient,
  title   = {Efficient Collaborative Perception With Integrated Uncertainty Estimation via Evidence Regression},
  author  = {Li, Wei and Ma, Lin and Chang, Haoze and He, Xiangyun and Huang, Longteng},
  journal = {IEEE Transactions on Intelligent Transportation Systems},
  volume  = {26},
  number  = {11},
  pages   = {20976--20989},
  year    = {2025},
  doi     = {10.1109/TITS.2025.3587766}
}
```

## 🙏 Acknowledgements

We thank [DiffLoc](https://github.com/liw95/DiffLoc), [RangeViT](https://github.com/valeoai/rangevit), [PoseDiffusion](https://github.com/facebookresearch/PoseDiffusion), [DINOv2](https://github.com/facebookresearch/dinov2), and [SPVNAS](https://github.com/mit-han-lab/spvnas) for their open-source contributions.

## 📄 License

See [LICENSE](LICENSE) for the repository's Apache-2.0 license. Referenced datasets, pretrained weights, and incorporated components remain subject to their respective terms.
