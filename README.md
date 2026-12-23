<div align="center">

# 🎨 CelebA DCGAN — Face Image Generation with PyTorch

**A Deep Convolutional Generative Adversarial Network (DCGAN) implemented in PyTorch to synthesize 64×64 RGB human face images from random latent noise.**

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-Deep%20Learning-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Torchvision](https://img.shields.io/badge/Torchvision-Image%20Transforms-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)](https://pytorch.org/vision/)
[![Jupyter](https://img.shields.io/badge/Jupyter-Notebook-F37626?style=for-the-badge&logo=jupyter&logoColor=white)](https://jupyter.org/)
[![Pillow](https://img.shields.io/badge/Pillow-Image%20Validation-4B8BBE?style=for-the-badge)](https://python-pillow.org/)
[![Matplotlib](https://img.shields.io/badge/Matplotlib-Visualization-11557C?style=for-the-badge)](https://matplotlib.org/)

</div>

---

## 📑 Table of Contents

- [Project Overview](#-project-overview)
- [Key Features](#-key-features)
- [Screenshots](#-screenshots)
- [Technology Stack](#-technology-stack)
- [Project Architecture](#-project-architecture)
- [Installation and Setup](#-installation-and-setup)
- [Environment Variables](#-environment-variables)
- [How to Run](#-how-to-run)
- [Usage Guide](#-usage-guide)
- [Project Structure](#-project-structure)
- [Future Improvements](#-future-improvements)
- [Contributing](#-contributing)
- [License](#-license)

---

## 🔍 Project Overview

This project implements a **Deep Convolutional Generative Adversarial Network (DCGAN)** in a self-contained Jupyter Notebook ([`GAN.ipynb`](GAN.ipynb)) using **PyTorch**. Trained on the **CelebA** (`img_align_celeba`) aligned face dataset, the model pits a `Generator` network against a `Discriminator` network:

- The **Generator** transforms a 100-dimensional random Gaussian noise vector (`Z_DIM = 100`) into a `64 × 64 × 3` RGB image through a series of transposed convolutions, batch normalization layers, and ReLU activations.
- The **Discriminator** evaluates `64 × 64 × 3` images using strided convolutions, batch normalization, and LeakyReLU activations to distinguish real dataset images from generated samples.

---

## ✨ Key Features

- **Resilient Custom Dataset Loader (`ImageProcessor`)**: Recursively discovers `.jpg`, `.jpeg`, and `.png` files under `./img_align_celeba` and verifies each image with `PIL.Image.verify()`, automatically skipping corrupted or unreadable files.
- **Automatic Device Selection**: Detects and selects `mps` (Apple Silicon), `cuda` (NVIDIA GPU), or falls back to `cpu`.
- **DCGAN Generator & Discriminator**: Symmetrical 5-layer convolutional architectures tailored for `64 × 64` RGB image synthesis.
- **DCGAN Weight Initialization**: Initializes convolutional weights from $\mathcal{N}(0, 0.02)$ and BatchNorm weights from $\mathcal{N}(1, 0.02)$ with zero bias via `initialize_weights`.
- **Adversarial Training Loop**: Uses Binary Cross-Entropy loss (`nn.BCELoss`) and Adam optimizers (`lr=2e-4`, `betas=(0.5, 0.999)`).
- **Live Sample Visualization**: Periodically logs `Loss D` and `Loss G` every 50 batches and renders a grid of 32 generated images from a fixed latent vector (`fixed_noise`) using `matplotlib`.

---

## 🖼️ Screenshots

> **Note:** Standalone screenshot assets are not currently included in the repository. Generated sample grids are displayed inline inside [`GAN.ipynb`](GAN.ipynb) during training.

| Training Stage | Description | Preview |
| :--- | :--- | :--- |
| **Initial Noise / Early Batches** | Random-looking outputs from `fixed_noise` | _Add screenshot here (e.g., `docs/epoch_0.png`)_ |
| **Mid / Final Training** | Emerging facial structures across 32-image grid | _Add screenshot here (e.g., `docs/epoch_4.png`)_ |

---

## 🛠️ Technology Stack

| Category | Technology | Purpose |
| :--- | :--- | :--- |
| **Language** | Python 3.10+ (tested on 3.13.9) | Core runtime |
| **Deep Learning** | PyTorch (`torch`, `torchvision`) | Neural networks, autograd, transforms, `DataLoader` |
| **Image Processing** | Pillow (`PIL`) | Image loading and corruption verification |
| **Visualization** | Matplotlib (`matplotlib.pyplot`) | Displaying generated image grids |
| **Numerical Computing** | NumPy (`numpy`) | Array utilities |
| **Environment** | Jupyter Notebook | Interactive development and execution |

---

## 🏗️ Project Architecture

```text
./img_align_celeba/
       │
       ▼
ImageProcessor (verifies & loads RGB images)
       │
       ▼
torchvision.transforms (Resize 64x64 → ToTensor → Normalize [-1, 1])
       │
       ▼
DataLoader (batch_size=128, shuffle=True)
       │
       ├──────────────────────────────────┐
       ▼                                  ▼
Real Batch (128, 3, 64, 64)       Random Noise z (128, 100, 1, 1)
       │                                  │
       │                                  ▼
       │                         Generator (ConvTranspose2d)
       │                                  │
       ▼                                  ▼
       └──────────► Discriminator ◄───────┘
                   (Conv2d + Sigmoid)
                          │
                          ▼
               BCELoss + Adam Updates
         (Logs & 32-image grid every 50 batches)
```

---

## ⚙️ Installation and Setup

### 1. Clone the Repository

```bash
git clone <your-repository-url>
cd GAN
```

### 2. Create and Activate a Virtual Environment

```bash
# Windows (PowerShell)
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# macOS / Linux
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Install Dependencies

Install PyTorch (see [pytorch.org](https://pytorch.org/get-started/locally/) for CUDA-specific builds if you have an NVIDIA GPU) along with the supporting packages used in `GAN.ipynb`:

```bash
pip install torch torchvision pillow matplotlib numpy tqdm jupyter
```

### 4. Prepare the Dataset

1. Download the **CelebA** aligned faces dataset (`img_align_celeba`).
2. Place the images inside `./img_align_celeba/` relative to the project root:

```text
GAN/
├── GAN.ipynb
└── img_align_celeba/
    └── img_align_celeba/
        ├── 000001.jpg
        ├── 000002.jpg
        └── ...
```

> `ImageProcessor` walks `./img_align_celeba` recursively and automatically skips any corrupted or unreadable image files.

---

## 🔐 Environment Variables

This project **does not use environment variables** or a `.env` file. All hyperparameters and paths are configured directly in [`GAN.ipynb`](GAN.ipynb).

---

## ▶️ How to Run

Launch Jupyter Notebook or JupyterLab from the project root:

```bash
jupyter notebook GAN.ipynb
```

Or using JupyterLab:

```bash
jupyter lab GAN.ipynb
```

Then run all cells sequentially from top to bottom (**Kernel → Restart & Run All**).

---

## 📖 Usage Guide

You can customize training behavior by editing the hyperparameters in **Cell 3** of [`GAN.ipynb`](GAN.ipynb):

| Parameter | Default | Description |
| :--- | :---: | :--- |
| `LEARNING_RATE` | `2e-4` | Learning rate for both `opt_gen` and `opt_disc` |
| `BATCH_SIZE` | `128` | Number of images per training batch |
| `IMAGE_SIZE` | `64` | Target spatial resolution (`64 × 64`) |
| `CHANNELS_IMG` | `3` | Number of color channels (RGB) |
| `Z_DIM` | `100` | Dimensionality of the latent noise vector |
| `NUM_EPOCHS` | `5` | Total number of training epochs |
| `FEATURES_DISC` | `64` | Base feature map multiplier for `Discriminator` |
| `FEATURES_GEN` | `64` | Base feature map multiplier for `Generator` |

During training:
- Every **50 batches**, the notebook prints the current epoch, batch index, `Loss D`, and `Loss G`.
- A `4 × 8` grid of **32 generated images** (sampled from `fixed_noise`) is plotted inline so you can visually track generator convergence.

---

## 📂 Project Structure

```text
GAN/
├── .gitignore              # Git ignore rules for datasets, caches, and environments
├── GAN.ipynb               # Main PyTorch DCGAN training & visualization notebook
├── README.md               # Project documentation
└── img_align_celeba/       # Local CelebA image dataset (ignored by Git)
```

---

## 🚀 Future Improvements

- [ ] Add a `requirements.txt` or `pyproject.toml` for reproducible dependency pinning.
- [ ] Save model checkpoints (`gen.state_dict()`, `disc.state_dict()`) periodically during training.
- [ ] Export generated sample grids to disk (e.g., `outputs/`) for timelapse comparison.
- [ ] Add a standalone Python training script (`train.py`) with CLI arguments alongside the notebook.
- [ ] Experiment with WGAN-GP or spectral normalization for improved training stability.

---

## 🤝 Contributing

Contributions are welcome! If you'd like to improve this project:

1. Fork the repository.
2. Create a feature branch (`git checkout -b feature/your-feature`).
3. Commit your changes (`git commit -m "Add your feature"`).
4. Push to the branch (`git push origin feature/your-feature`).
5. Open a Pull Request.

---

## 📄 License

No `LICENSE` file is currently present in this repository. If you plan to make this project open source, consider adding an appropriate license (such as the [MIT License](https://choosealicense.com/licenses/mit/)) before publishing.
