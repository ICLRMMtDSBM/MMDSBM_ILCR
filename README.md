# Multi-Marginal Schrödinger Bridges (MMDSBM)

Official PyTorch implementation of **Iterative Markovian Fitting for Multi-Marginal Schrödinger Bridges**,  
developed as part of the thesis *Dynamical Multi-Marginal Schrödinger Bridge: Application to Video Generation from Static and Unpaired Data*.  

This repository provides both the **theoretical extension** of Schrödinger Bridges to the multi-marginal case,  
and a **practical implementation** that scales from toy 2D problems to high-dimensional biological and image datasets.

---

## Codebases

This repository is organized into **two complementary codebases**:

### 🔹 `MMtDSBM_CLASSIC`  
- Implements toy examples and controlled benchmarks  
- Scales to problems up to **500 dimensions**  
- Includes preliminary support for **flattened latent video generation**  

### 🔹 `MMtDSBM_VIDEO`  
- Dedicated to **video generation** with **unpaired snapshots**  
- Designed to handle datasets up to **3 × 128 × 128 resolution**  
- Provides tools tailored to spatio-temporal learning  

---

## Features

- **Multi-marginal extension** of the Schrödinger Bridge problem  
- Implementation of **Iterative Markovian Fitting (IMF)** in multi-marginal with convergence guarantees  
- Neural parameterizations for forward/backward drifts  
- Support for **2D toy experiments**, **Gaussian benchmarks**, **RNA-seq data**, and **image datasets (MNIST, Biotine)**  
- Efficient training with **parallelization**, **vectorization**, and **GPU acceleration**  

---
