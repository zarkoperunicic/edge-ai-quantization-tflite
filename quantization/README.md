# MobileNetV2 training and quantization

The experiments compare accuracy, inference latency and model size for grapevine disease classification. Dataset A uses Kaggle images. Dataset B uses Mendeley images and adds quantization-aware training (QAT).

## Inspect the published results

- [Comparison across both datasets](benchmark_results/tradeoff_analysis/tradeoff_summary_all_datasets.md)
- [Five runs per dataset](benchmark_results/)
- [Calibration sample experiments](benchmark_results/ptq_rep_sensitivity_dataset_b/)
- [QAT prediction checks](dataset_b_qat_verification/)

Each summary averages five benchmark runs. The plots omit dynamic-range INT8 because its latency is much higher. The tables include all variants. Paths in the published logs are relative to this directory.

## Rebuild the summaries from the logs

Run the commands below from `quantization/` in a Python 3.10 environment. The requirements specify minimum versions. See the [software environment](../README.md#software-environment) for the versions used in the experiments.

```bash
python -m pip install -r requirements.txt
python 05_tradeoff_analysis.py --output-dir ../../analysis-preview
```

This reads the saved benchmark logs without training models or loading images. The separate output directory keeps the published summaries and plots intact.

## Prepare the images

Follow the [data preparation guide](../data_preparation/README.md). Copy the two generated split directories here. Each must contain `train/`, `val/` and `test/` with class subdirectories.

| GRAPE_DATASET | Source | Expected directory |
|---|---|---|
| A | Kaggle | `SPLIT_kaggle_clean_70_15_15_seed42/` |
| B | Mendeley | `SPLIT_mendeley_clean_70_15_15_seed42/` |

## Train and convert

Select the dataset in the current shell. The default is A. Repeat the workflow with B to train the second model.

- PowerShell — `$env:GRAPE_DATASET = "A"`
- Bash — `export GRAPE_DATASET=A`

```bash
python 01_mobilenetv2_baseline_grape.py
python 02a_export_inference_savedmodel.py
python 02c_tflite_convert_fp32.py
python 02_tflite_convert_fp16_int8.py
python 02b_tflite_convert_int8_full.py
```

The conversion scripts produce FP32, FP16, dynamic-range INT8 and full-integer INT8 TensorFlow Lite models. Checkpoints and model files stay under `artifacts/` and are excluded from Git.

### Additional steps for dataset B

After training the B baseline, export its weights before fine-tuning. The QAT script reads the NumPy archive produced by the export script.

```bash
python 06_export_b_headonly_weights.py
python 04_qat_finetune_dataset_b.py
```

## Benchmark the selected dataset

```bash
python 03_benchmark_tflite.py
python 03_confusion_matrix_tflite.py
```

The benchmark prints results to the console. To repeat the analysis, save each run separately using the filenames in [benchmark_results](benchmark_results/) as examples. Use a separate input directory and pass it to `05_tradeoff_analysis.py` with `--input-dir`. Review local paths before sharing new logs.

See the [experimental setup](../README.md#experimental-setup) for the laptop specifications and benchmark settings.
