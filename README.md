<h1 align="center">World Models as Non-Fading Diversity</h1>

<h3 align="center">Probabilistic 3D JEPA for Hybrid Digital-Analog Semantic Communication</h3>

<p align="center">Yunfan Bai, Yuwen Qian, Cheng Zeng, Yiyang Ni, Zhaohui Yang, Shuning Zhang, Feng Shu, Jun Li</p>

<p align="center">
  <a href="https://arxiv.org/abs/2612.20446"><img src="https://img.shields.io/badge/arXiv-2612.20446-B31B1B?logo=arxiv&logoColor=white" alt="arXiv"></a>
  <a href="https://jepa-wm-semcom.github.io/"><img src="https://img.shields.io/badge/Project-Interactive%203D%20Demo-0D9488" alt="Project page"></a>
  <a href="https://github.com/LanceAnlan/JEPA-WM-SemCom/releases/tag/v1.0"><img src="https://img.shields.io/badge/Dataset-Multi--UAV%20RGB--D-2E8B57" alt="Dataset"></a>
  <img src="https://img.shields.io/badge/PyTorch-2.2%2B-EE4C2C?logo=pytorch&logoColor=white" alt="PyTorch">
</p>

<p align="center">
  <a href="https://arxiv.org/abs/2612.20446">Paper</a> •
  <a href="https://jepa-wm-semcom.github.io/">Project Page</a> •
  <a href="#demo">Demo</a> •
  <a href="#framework">Framework</a> •
  <a href="#getting-started">Getting Started</a> •
  <a href="#datasets">Datasets</a> •
  <a href="#citation">Citation</a>
</p>

<p align="center"><img src="assets/paris_flight.gif" width="97%" alt="3D semantic segmentation along the Champs-Élysées"></p>

## Overview

<img src="assets/system_model.jpg" width="42%" align="right" alt="System model">

UAVs, vehicles, and roadside units observe a common 3D scene and upload semantics to an edge fusion center. In block fading, the semantics of a single frame are lost in a deep fade, while most of the scene remains unchanged and is already known at the center.

We place a probabilistic 3D JEPA world model at the fusion center and decode with the accumulated scene knowledge as side information:

- **Theory.** The world-model prior is proved to be equivalent to a non-fading diversity branch.
- **Transmission.** A digital layer carries Slepian–Wolf coded semantic decisions, and an analog layer carries linear measurements of JEPA latents.
- **Lightweight nodes.** The center plans the transmission through downlink feedback, and the nodes remain stateless.

<br clear="right">

## Demo

### Digital twin of Paris

<p align="center">
  <img src="assets/paris_orbit.gif" width="48.5%" alt="3D semantic segmentation around the Arc de Triomphe">
  <img src="assets/paris_street.gif" width="48.5%" alt="3D semantic segmentation at street level">
</p>

Five UAVs observe Paris with RGB cameras and LiDAR, and the fusion center segments the whole avenue in 3D from the received semantics. The digital twin is built on NVIDIA Sionna RT and models off-the-shelf hardware: an Ouster OS1 LiDAR, a global-shutter RGB camera, an NVIDIA Jetson Orin NX, and a USRP B205mini-i radio on each UAV, and a USRP B210 at the edge server.

### Interactive viewer

<p align="center"><a href="https://jepa-wm-semcom.github.io/"><img src="assets/demo.gif" width="80%" alt="Interactive 3D demo"></a></p>

The [project page](https://jepa-wm-semcom.github.io/) streams the fused 3D semantics of multiple scenes in the browser under different SNRs and bandwidth ratios.

## Framework

### World model as a non-fading diversity branch

For a semantic decision fused from $n$ measurements over independent Rayleigh fading blocks, the error probability with the world-model prior is

```math
P_{\mathrm{e}}=\frac{1}{\pi}\int_{0}^{\pi/2}\underbrace{\exp\left(-\frac{\rho_{\mathrm{p}}}{\sin^{2}\phi}\right)}_{\text{world model}}\ \underbrace{\left(\frac{\sin^{2}\phi}{\sin^{2}\phi+\rho_{\mathrm{m}}}\right)^{n}}_{n\text{ fading branches}}\mathrm{d}\phi\ \le\ \frac{1}{2}\,e^{-\rho_{\mathrm{p}}}\left(1+\rho_{\mathrm{m}}\right)^{-n},
```

where $`\rho_{\mathrm{p}}`$ and $`\rho_{\mathrm{m}}`$ denote the equivalent SNRs of the prior and of each measurement, respectively.

<img src="assets/diversity.png" width="40%" align="right" alt="Error probability with and without the world-model prior">

- Each measurement acts as a Rayleigh-faded branch and provides one order of diversity.
- The world-model prior acts as a branch with a constant SNR, which is independent of fading.
- The prior reduces the error probability by a factor of at least $`e^{\rho_{\mathrm{p}}}`$ at any SNR and consumes no channel use.
- The analysis determines the fusion rule and the feedback metric, and a closed-form MMSE distortion determines the JEPA training criterion.

<br clear="right">

### System

<p align="center"><img src="assets/framework.png" width="97%" alt="Framework"></p>

1. **Node.** An RGB-D encoder outputs a class decision and a JEPA latent for each token.
2. **Digital layer.** The decisions are Slepian–Wolf coded and decoded with the world-model posterior.
3. **Analog layer.** The latents are measured in the discriminant subspace and recovered with the JEPA prediction as the prior.
4. **World model.** The center updates Gaussian voxel states in information form and feeds back the posterior error probability, which allocates the measurements and orders the decisions of the next frame.

## Getting Started

```bash
git clone https://github.com/LanceAnlan/JEPA-WM-SemCom.git
cd JEPA-WM-SemCom
pip install -r requirements.txt
python main.py
```

`python main.py` downloads the dataset, trains the system, and tests it over all SNRs and bandwidth ratios. The settings are at the top of [`main.py`](main.py): switch `mode` between `train` and `test`, choose the `dataset`, and change the number of nodes, the SNR, or the bandwidth ratio. Each setting is also a command-line argument:

```bash
python main.py --dataset v2x
python main.py --mode test --dataset uav5 --nodes 5
```

A CUDA GPU with 8 GB of memory is sufficient. On Windows, install the CUDA build of [PyTorch](https://pytorch.org/get-started/locally/) first.

| File | Content |
|---|---|
| `main.py` | entry point and settings |
| `train.py` | training, validation, and test |
| `modules.py` | encoder, channel, digital and analog layers, world model |
| `dataset.py` | download and loading of the datasets |
| `utils.py` | geometry, losses, and metrics |

## Datasets

| `dataset` | Nodes | Frames (train / val / test) | Source |
|---|---|---|---|
| `uav5` | 5 UAVs, wide-area formation | 2410 / 482 / 482 | [release](https://github.com/LanceAnlan/JEPA-WM-SemCom/releases/tag/v1.0) |
| `uav3` | 3 UAVs, close range | 4387 / 882 / 882 | [release](https://github.com/LanceAnlan/JEPA-WM-SemCom/releases/tag/v1.0) |
| `v2x` | roadside unit and 2 vehicles | 2000 / 500 / 500 | [V2X-Sim 2.0](https://huggingface.co/datasets/ai4ce-drive/V2X-Sim-2.0) |

Each frame contains synchronized RGB images, depth maps, semantic labels, and camera poses of all nodes. All datasets are prepared automatically in `data/` at the first run.

## Citation

```bibtex
@article{bai2026world,
  title   = {World Models as Non-Fading Diversity: Probabilistic 3D JEPA for Hybrid Digital-Analog Semantic Communication},
  author  = {Bai, Yunfan and Qian, Yuwen and Zeng, Cheng and Ni, Yiyang and Yang, Zhaohui and Zhang, Shuning and Shu, Feng and Li, Jun},
  journal = {arXiv preprint arXiv:2612.20446},
  year    = {2026}
}
```
