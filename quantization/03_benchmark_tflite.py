from __future__ import annotations

from project_paths import resolve_dataset
from tflite_benchmark_utils import (
    benchmark_latency_and_ram,
    evaluate_accuracy,
    list_images_with_labels,
    load_image_preprocessed_qat,
    load_image_uint8_like_keras,
    make_interpreter,
    mb,
)

CFG = resolve_dataset()
TEST_DIR = CFG.test_dir


def build_models():
    if CFG.code == "A":
        return [
            ("FP32_TFLITE", CFG.tflite_dir / "dataset_a_baseline_fp32.tflite"),
            ("FP16_PTQ", CFG.tflite_dir / "dataset_a_baseline_fp16_ptq.tflite"),
            ("INT8_DYNAMIC", CFG.tflite_dir / "dataset_a_baseline_int8_dynamic.tflite"),
            ("INT8_FULL_PTQ", CFG.tflite_dir / "dataset_a_baseline_int8_full_ptq.tflite"),
        ]

    return [
        ("FP32_TFLITE", CFG.tflite_dir / "dataset_b_baseline_fp32.tflite"),
        ("FP16_PTQ", CFG.tflite_dir / "dataset_b_baseline_fp16_ptq.tflite"),
        ("INT8_DYNAMIC", CFG.tflite_dir / "dataset_b_baseline_int8_dynamic.tflite"),
        ("INT8_FULL_PTQ", CFG.tflite_dir / "dataset_b_baseline_int8_full_ptq.tflite"),
        ("QAT_INT8", CFG.artifacts_dir / "dataset_b_qat_int8.tflite"),
    ]


MODELS = build_models()

NUM_THREADS = 4
WARMUP = 50
RUNS = 500
MAX_TEST_SAMPLES = None


def main():
    class_names, items = list_images_with_labels(TEST_DIR)
    print("Dataset:", CFG.code)
    print("Split root:", CFG.split_root)
    print("Classes:", class_names)
    print("Test samples:", len(items))

    sample_img_path, _ = items[0]

    for name, model_path in MODELS:
        if not model_path.exists():
            print("\n==============================")
            print(f"MODEL: {name}")
            print(f"Path : {model_path}")
            print("Status: missing, skipping.")
            continue

        print("\n==============================")
        print(f"MODEL: {name}")
        print(f"Path : {model_path}")
        print(f"Size : {mb(model_path):.2f} MB")

        interp = make_interpreter(model_path, num_threads=NUM_THREADS)

        if name == "QAT_INT8":
            sample_input = load_image_preprocessed_qat(sample_img_path)
        else:
            sample_input = load_image_uint8_like_keras(sample_img_path)

        avg, p50, p95, ram_peak_mb = benchmark_latency_and_ram(
            interp,
            sample_input,
            warmup=WARMUP,
            runs=RUNS,
        )
        print(f"Latency avg : {avg:.2f} ms")
        print(f"Latency p50 : {p50:.2f} ms")
        print(f"Latency p95 : {p95:.2f} ms")
        print(f"RAM peak    : {ram_peak_mb:.1f} MB (RSS)")

        interp_acc = make_interpreter(model_path, num_threads=NUM_THREADS)
        image_loader = load_image_preprocessed_qat if name == "QAT_INT8" else load_image_uint8_like_keras
        acc, n = evaluate_accuracy(
            interp_acc,
            items,
            image_loader=image_loader,
            max_test_samples=MAX_TEST_SAMPLES,
        )
        print(f"Test accuracy: {acc:.4f}  (N={n})")

    print("\nDone.")


if __name__ == "__main__":
    main()
