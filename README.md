# Edge AI Model Quantization with TensorFlow Lite

This repository contains the experimental work conducted as part of
my master's thesis on Edge AI model quantization in IoT systems.

The project investigates how different quantization techniques affect
the classification accuracy, inference latency and model size of
MobileNetV2 using two grapevine disease image datasets.

## Methods

Five model variants were evaluated:

- FP32 — baseline model
- FP16 — post-training quantization
- INT8 Dynamic — dynamic range quantization
- INT8 Full — full integer post-training quantization (PTQ)
- INT8 QAT — quantization-aware training (Dataset B only)

The objective was to evaluate the trade-offs between predictive
performance and computational efficiency.

## Results

Results are averaged across five independent benchmark runs.
The Pareto front identifies models for which no other variant improves
accuracy or p95 latency without worsening the other metric. The charts
show accuracy changes relative to FP32 in percentage points (pp).
Dynamic INT8 is included in the analysis but omitted from the charts
because its high latency would compress the horizontal scale.

### Dataset A — Kaggle

| Model | Accuracy (%) | P95 Latency (ms) | Size (MB) |
|---|---:|---:|---:|
| FP32 | 98.96 | 4.45 | 8.47 |
| FP16 PTQ | 98.96 | 4.34 | 4.26 |
| INT8 Dynamic | 98.84 | 93.34 | 2.39 |
| INT8 Full PTQ | 98.72 | 3.56 | 2.59 |

![Dataset A Pareto front for FP16 PTQ and full INT8 PTQ](quantization/benchmark_results/tradeoff_analysis/dataset_a_pareto_delta_accuracy_vs_p95.png)

### Dataset B — Mendeley

| Model | Accuracy (%) | P95 Latency (ms) | Size (MB) |
|---|---:|---:|---:|
| FP32 | 89.44 | 4.79 | 8.47 |
| FP16 PTQ | 89.44 | 4.41 | 4.26 |
| INT8 Dynamic | 88.89 | 90.80 | 2.39 |
| INT8 Full PTQ | 88.61 | 3.57 | 2.59 |
| INT8 QAT | 90.00 | 3.58 | 2.59 |

![Dataset B Pareto front for full INT8 PTQ and INT8 QAT](quantization/benchmark_results/tradeoff_analysis/dataset_b_pareto_delta_accuracy_vs_p95.png)

## Key Findings

- Full integer quantization reduced model size by approximately
  69% compared with the FP32 baseline.
- FP16 quantization preserved classification accuracy on both
  datasets while reducing model size by approximately 50%.
- Quantization-aware training achieved the highest accuracy on
  Dataset B, exceeding the FP32 baseline by 0.56 percentage points.
- Dynamic range quantization resulted in significantly higher
  inference latency in the tested environment.

## Experimental Setup

| Parameter | Value |
|---|---|
| Device | HP 255 G8 Notebook PC |
| CPU | AMD Ryzen 3 5300U |
| Physical cores | 4 |
| Logical threads | 8 |
| RAM | 8 GB |
| Operating system | Windows 11 Pro |
| Architecture | MobileNetV2 |
| Framework | TensorFlow / TensorFlow Lite |
| Inference | CPU only, TensorFlow Lite with XNNPACK |
| GPU acceleration | Disabled |
| Benchmark threads | 4 |
| Batch size | 1 |
| Warm-up iterations | 50 |
| Benchmark iterations | 500 |
| Benchmark runs | 5 |
| Random seed | 42 |

### Software Environment

The experiments used Python 3.10.11, TensorFlow 2.18.0, Keras 3.8.0,
NumPy 1.26.4 and psutil 5.9.0.

## Dataset Sources

Both datasets were accessed in May 2026.

- **Dataset A** — [Grapevine Disease Dataset (Original)](https://www.kaggle.com/datasets/rm1000/grape-disease-dataset-original), Kaggle.
- **Dataset B** — Shikalgar et al. (2024). [Grape Disease](https://data.mendeley.com/datasets/wkymf8bhcg/1), Mendeley Data, Version 1.
  DOI [10.17632/wkymf8bhcg.1](https://doi.org/10.17632/wkymf8bhcg.1). Licensed under CC BY 4.0.

## Data Preparation

Both datasets were checked for exact and near-duplicate images
before being split into training, validation and test sets.
The counts below refer to the cleaned datasets used in the experiments.

| Dataset | Training | Validation | Test | Total |
|---|---:|---:|---:|---:|
| Kaggle | 4,027 | 864 | 862 | 5,753 |
| Mendeley | 1,684 | 362 | 360 | 2,406 |

The data preparation scripts, duplicate detection reports and
split manifests are included in the repository.

## Repository Structure

| Directory | Description |
|---|---|
| [quantization](./quantization/) | Model training, quantization, benchmarking and analysis |
| [data_preparation](./data_preparation/) | Duplicate detection and dataset preparation |

## Getting Started

The [benchmark summaries](quantization/benchmark_results/tradeoff_analysis/) and [run logs](quantization/benchmark_results/) are available without downloading the datasets.

```bash
git clone https://github.com/zarkoperunicic/edge-ai-quantization-tflite.git
cd edge-ai-quantization-tflite/quantization
python -m pip install numpy matplotlib
python 05_tradeoff_analysis.py --output-dir ../../analysis-preview
```

To train the models, follow the [data preparation guide](data_preparation/README.md) and the [training and quantization guide](quantization/README.md).

## Limitations

- Benchmarks ran on a single laptop CPU with GPU acceleration disabled.
  Performance may differ on embedded and mobile devices.
- Quantization-aware training was evaluated only on Dataset B.
- Raw datasets and trained models are excluded due to their size.
