# GPU ML Benchmarking — RAPIDS cuML vs SparkML

## 📌 Objective

This project benchmarks the performance (speed and accuracy) of **RAPIDS cuML** (GPU-accelerated) and **SparkML (PySpark)** using the same machine learning pipelines.  
The goal is to measure how GPU acceleration impacts training time and model accuracy compared to CPU-based distributed processing.

---

## 🧪 Experimental Setup

### Algorithms Compared
- **SparkML:** RandomForestClassifier (from PySpark MLlib)
- **RAPIDS cuML:** cuml.ensemble.RandomForestClassifier (GPU-accelerated)

### Dataset
- **Dataset used:** Breast Cancer dataset (`breast-cancer_scale.txt`)
- **Task:** Binary classification

---

## 🖥️ Hardware and Environment

### Requirements
To reproduce these results, install:

- **Docker** (≥ 24.0)
- **Make**
- **Python** 3.9.x
- **NVIDIA GPU** with CUDA ≥ 11.2 support and drivers installed

---

### Environment Setup

All dependencies are encapsulated inside a Docker container based on:
**rapidsai/rapidsai:23.08a-cuda11.2.2-py3.9**


This image includes:
- RAPIDS cuDF, cuML, cuIO
- CUDA 11.2
- Python 3.9
- PySpark

---

## ⚙️ How to Run

### 1. Clone the repository
```bash
git clone https://github.com/tuusuario/gpu-ml-benchmarking-rapids-vs-spark.git
cd gpu-ml-benchmarking-rapids-vs-spark
```
### 2. Build the Docker image
```bash
make run
```
This command:
- Launches a container named rapids_dev
- Mounts your local project into /workspace
- Grants access to all GPUs
- Opens a shell session ready to execute pipelines

### 3. Run the benchmark inside the container
Run the SparkML and RAPIDS comparison:
```bash
python -m main
```

To see the results outside Docker
```bash
docker cp rapids_dev:/workspace/timing_comparison.png ./
docker cp rapids_dev:/workspace/benchmark_results.csv ./
```

## 🧱 Project Tree


```
gpu-ml-benchmarking-rapids-vs-spark


├─ README.md
├─ .env
├─ breast-cancer_scale.txt
├─ Dockerfile
├─ main.py
├─ Makefile
└─ requirements.txt

```