# 🚀 Tensor Processing Unit (TPU) - A Deep Dive

## 📌 Project Overview

This project presents a detailed study of **Tensor Processing Units (TPUs)** — custom-built ASICs (Application-Specific Integrated Circuits) developed by **Google** to accelerate machine learning workloads, especially deep learning.

The objective is to provide a clear understanding of TPU architecture, working principles, performance, and comparison with other processing units, along with its applications and future trends.

## Research presentation

[View the accompanying TPU presentation](Tensor%20Processing%20Unit.pptx).

This repository contains an educational overview rather than a benchmark implementation. Hardware specifications, architecture and performance vary across TPU generations; numerical examples below should be read in their original historical context.

## 📖 Table of Contents

- [What is a TPU?](#what-is-a-tpu)
- [Why Was the TPU Built?](#why-was-the-tpu-built)
- [Tensor: The Core Concept](#tensor-the-core-concept)
- [TPU Architecture](#tpu-architecture)
- [TPU Working Mechanism](#tpu-working-mechanism)
- [Programming Frameworks](#programming-frameworks)
- [Parallelism & Memory](#parallelism--memory)
- [Applications and Use Cases](#applications-and-use-cases)
- [Performance Metrics](#performance-metrics)
- [Trade-offs](#trade-offs)
- [Trends and Future Innovations](#trends-and-future-innovations)
- [Team](#team)

## 💡 What is a TPU?

A **Tensor Processing Unit (TPU)** is a custom ASIC by Google designed to handle intensive computation in machine learning models. TPUs are highly optimized for:

- Machine Learning Acceleration  
- Efficient Matrix Multiplication  
- Large Workload Processing  

## 🧠 Why Was the TPU Built?

General-purpose processors reached physical limitations, especially in AI workloads. Google's response was to design TPUs in 2015 to meet rising demand for deep learning compute.

## 🔢 Tensor: The Core Concept

A **Tensor** is a multi-dimensional array. It generalizes scalars, vectors, and matrices, and is the backbone of computations in neural networks.

## 🏗️ TPU Architecture

The architecture consists of:

- **Matrix Multiply Unit (MXU)** – Heart of the TPU (256×256 MACs)
- **Unified Buffer (UB)** – Fast intermediate storage
- **Activation Unit**
- **High-Bandwidth Memory (HBM)** – For rapid data access

> The MXU can perform 256k operations/cycle using systolic execution and 8-bit multiply & add operations.

## ⚙️ TPU Working Mechanism

- **Compiled using XLA** (Accelerated Linear Algebra) JIT compiler.
- XLA compiles ML models into optimized machine code for TPU execution.
- Operates in a pipelined and massively parallel fashion.

## 🧪 Programming Frameworks

- **TensorFlow**
- **PyTorch/XLA**
- **JAX**

## 🧮 Parallelism & Memory

- **SIMD**: Single Instruction, Multiple Data
- **Pipelined Execution**: Keeps all units busy
- **On-Chip Memory**: Reduces main memory bottlenecks
- **Data Prefetching**: Reduces idle latency

## 📱 Applications and Use Cases

TPUs are actively used in:

- Google Search and Speech Recognition  
- Google Lens for Translation and Image Scanning  
- Google Photos  
- Neural network training (e.g., ResNet-50)  

> Note: TPUs are available as paid services on Google Cloud.

## 📊 Performance Metrics

- **FLOPS** – Theoretical compute capacity  
- **Throughput** – Real-world work completed  
- **Power Consumption** – Energy usage  
- **Latency** – Response time  

Example: TPU half-pod (32 TPUs) can train **ResNet-50** in ~30 minutes!

## ⚖️ Trade-offs

| Trade-off             | Explanation |
|----------------------|-------------|
| Performance vs Power | High compute, may increase energy use |
| Performance vs Cost  | TPUs are expensive but effective |
| Performance vs Flexibility | Limited to specific ML tasks |

## 🔭 Trends and Future Innovations

- **Specialization**: Rise of AI-specific chips like NPUs, ASICs  
- **Parallelism & Customization**: For AI acceleration  
- **Hybrid Architectures**: Combining CPUs, GPUs, TPUs  
- **FPGAs & Reprogrammable Chips**: Gaining popularity  
- **7+ TPU Versions**: In just 9 years by Google  

## 👨‍💻 Team

- **Jasim Abrar** — F2022376138  
- **Hamza Asif** — F2022376135  
- **M. Usman** — F2022376068  

## ❓ Questions?

Feel free to reach out via issues or discussions in this repository.
