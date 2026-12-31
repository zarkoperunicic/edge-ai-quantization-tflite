from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import keras
import numpy as np
import tensorflow as tf

from project_paths import resolve_dataset
from tflite_benchmark_utils import (
    list_images_with_labels,
    load_image_preprocessed_qat,
    load_image_uint8_like_keras,
    make_interpreter,
)


ImageLoader = Callable[[Path], np.ndarray]

DEFAULT_DATASET = "B"
DEFAULT_NUM_THREADS = 4
DEFAULT_OUTPUT_DIRNAME = "qat_verification"
REPO_ROOT = Path(__file__).resolve().parent


@dataclass(frozen=True)
class ModelSpec:
    name: str
    backend: str
    path: Path
    input_mode: str
    enabled: bool = True


@dataclass
class ModelResult:
    name: str
    backend: str
    model_path: str
    input_mode: str
    input_dtype: str
    input_quantization: str
    accuracy: float | None
    correct: int
    total: int
    load_status: str
    note: str


def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Verify whether Dataset B QAT INT8 really outperforms the FP32 baseline "
            "under the same test set and preprocessing protocol."
        )
    )
    parser.add_argument(
        "--dataset",
        default=DEFAULT_DATASET,
        help=f"Dataset code. Default: {DEFAULT_DATASET}.",
    )
    parser.add_argument(
        "--num-threads",
        type=int,
        default=DEFAULT_NUM_THREADS,
        help=f"TFLite interpreter thread count. Default: {DEFAULT_NUM_THREADS}.",
    )
    parser.add_argument(
        "--max-test-samples",
        type=int,
        default=None,
        help="Optional cap for a quick dry run.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Optional output directory. Default: artifacts/<dataset>/qat_verification.",
    )
    parser.add_argument(
        "--probe-alt-preprocess",
        action="store_true",
        help="Also evaluate each TFLite model with the opposite preprocessing to catch pipeline mistakes.",
    )
    return parser.parse_args()


def get_loader(input_mode: str) -> ImageLoader:
    if input_mode == "raw_0_255":
        return load_image_uint8_like_keras
    if input_mode == "neg1_1":
        return load_image_preprocessed_qat
    raise ValueError(f"Unsupported input mode: {input_mode}")


def get_alternate_loader(input_mode: str) -> ImageLoader:
    return load_image_preprocessed_qat if input_mode == "raw_0_255" else load_image_uint8_like_keras


def quantization_to_text(details: dict) -> str:
    scale, zero_point = details.get("quantization", (0.0, 0))
    return f"(scale={scale}, zero_point={zero_point})"


def build_model_specs(cfg) -> list[ModelSpec]:
    specs = [
        ModelSpec(
            name="BASELINE_KERAS_FP32",
            backend="keras",
            path=cfg.artifacts_dir / f"{cfg.run_name}_baseline_fp32.keras",
            input_mode="raw_0_255",
        ),
        ModelSpec(
            name="BASELINE_TFLITE_FP32",
            backend="tflite",
            path=cfg.tflite_dir / f"{cfg.run_name}_baseline_fp32.tflite",
            input_mode="raw_0_255",
        ),
        ModelSpec(
            name="BASELINE_TFLITE_INT8_FULL_PTQ",
            backend="tflite",
            path=cfg.tflite_dir / f"{cfg.run_name}_baseline_int8_full_ptq.tflite",
            input_mode="raw_0_255",
            enabled=(cfg.tflite_dir / f"{cfg.run_name}_baseline_int8_full_ptq.tflite").exists(),
        ),
        ModelSpec(
            name="QAT_KERAS_FLOAT",
            backend="keras_qat",
            path=cfg.artifacts_dir / f"{cfg.run_name}_qat_fp32.keras",
            input_mode="neg1_1",
            enabled=(cfg.artifacts_dir / f"{cfg.run_name}_qat_fp32.keras").exists(),
        ),
        ModelSpec(
            name="QAT_TFLITE_INT8",
            backend="tflite",
            path=cfg.artifacts_dir / f"{cfg.run_name}_qat_int8.tflite",
            input_mode="neg1_1",
            enabled=(cfg.artifacts_dir / f"{cfg.run_name}_qat_int8.tflite").exists(),
        ),
    ]
    return [spec for spec in specs if spec.enabled]


def load_keras_model(spec: ModelSpec):
    if spec.name == "BASELINE_KERAS_FP32":
        return keras.models.load_model(spec.path)

    if spec.name == "QAT_KERAS_FLOAT":
        import tf_keras as legacy_keras
        import tensorflow_model_optimization as tfmot

        with tfmot.quantization.keras.quantize_scope():
            return legacy_keras.models.load_model(spec.path, compile=False)

    raise ValueError(f"Unsupported Keras spec: {spec.name}")


def run_tflite_predictions(
    spec: ModelSpec,
    items,
    *,
    image_loader: ImageLoader,
    num_threads: int,
    max_test_samples: int | None,
):
    interpreter = make_interpreter(spec.path, num_threads=num_threads)
    input_details = interpreter.get_input_details()[0]
    output_details = interpreter.get_output_details()[0]

    dummy = np.expand_dims(image_loader(items[0][0]), axis=0).astype(input_details["dtype"])
    interpreter.resize_tensor_input(input_details["index"], dummy.shape, strict=False)
    interpreter.allocate_tensors()

    rows = []
    correct = 0
    total = 0

    for index, (img_path, y_true) in enumerate(items):
        if max_test_samples is not None and index >= max_test_samples:
            break

        x = np.expand_dims(image_loader(img_path), axis=0).astype(input_details["dtype"])
        interpreter.set_tensor(input_details["index"], x)
        interpreter.invoke()
        output = interpreter.get_tensor(output_details["index"])[0]
        y_pred = int(np.argmax(output))
        confidence = float(np.max(output))

        correct += int(y_pred == y_true)
        total += 1
        rows.append(
            {
                "path": str(img_path),
                "y_true": int(y_true),
                "y_pred": y_pred,
                "confidence": confidence,
                "correct": int(y_pred == y_true),
            }
        )

    result = ModelResult(
        name=spec.name,
        backend=spec.backend,
        model_path=str(spec.path),
        input_mode=spec.input_mode,
        input_dtype=np.dtype(input_details["dtype"]).name,
        input_quantization=quantization_to_text(input_details),
        accuracy=(correct / total) if total else None,
        correct=correct,
        total=total,
        load_status="ok",
        note="",
    )
    return result, rows


def run_keras_predictions(
    spec: ModelSpec,
    items,
    *,
    image_loader: ImageLoader,
    max_test_samples: int | None,
):
    model = load_keras_model(spec)
    dtype_name = np.dtype(tf.as_dtype(model.input.dtype).as_numpy_dtype).name

    rows = []
    correct = 0
    total = 0

    for index, (img_path, y_true) in enumerate(items):
        if max_test_samples is not None and index >= max_test_samples:
            break

        x = np.expand_dims(image_loader(img_path), axis=0).astype(dtype_name)
        output = model(x, training=False).numpy()[0]
        y_pred = int(np.argmax(output))
        confidence = float(np.max(output))

        correct += int(y_pred == y_true)
        total += 1
        rows.append(
            {
                "path": str(img_path),
                "y_true": int(y_true),
                "y_pred": y_pred,
                "confidence": confidence,
                "correct": int(y_pred == y_true),
            }
        )

    result = ModelResult(
        name=spec.name,
        backend=spec.backend,
        model_path=str(spec.path),
        input_mode=spec.input_mode,
        input_dtype=dtype_name,
        input_quantization="n/a",
        accuracy=(correct / total) if total else None,
        correct=correct,
        total=total,
        load_status="ok",
        note="",
    )
    return result, rows


def evaluate_model(
    spec: ModelSpec,
    items,
    *,
    num_threads: int,
    max_test_samples: int | None,
):
    image_loader = get_loader(spec.input_mode)
    try:
        if spec.backend == "tflite":
            return run_tflite_predictions(
                spec,
                items,
                image_loader=image_loader,
                num_threads=num_threads,
                max_test_samples=max_test_samples,
            )
        if spec.backend in {"keras", "keras_qat"}:
            return run_keras_predictions(
                spec,
                items,
                image_loader=image_loader,
                max_test_samples=max_test_samples,
            )
        raise ValueError(f"Unsupported backend: {spec.backend}")
    except Exception as exc:
        result = ModelResult(
            name=spec.name,
            backend=spec.backend,
            model_path=str(spec.path),
            input_mode=spec.input_mode,
            input_dtype="n/a",
            input_quantization="n/a",
            accuracy=None,
            correct=0,
            total=0,
            load_status="failed",
            note=f"{type(exc).__name__}: {exc}",
        )
        return result, []


def evaluate_alt_preprocess_accuracy(
    spec: ModelSpec,
    items,
    *,
    num_threads: int,
    max_test_samples: int | None,
) -> float | None:
    if spec.backend != "tflite":
        return None

    alt_loader = get_alternate_loader(spec.input_mode)
    result, _rows = run_tflite_predictions(
        spec,
        items,
        image_loader=alt_loader,
        num_threads=num_threads,
        max_test_samples=max_test_samples,
    )
    return result.accuracy


def write_summary_csv(rows: list[dict], output_path: Path) -> None:
    fieldnames = list(rows[0].keys()) if rows else []
    with output_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def merge_sample_rows(class_names, items, model_predictions: dict[str, list[dict]]) -> list[dict]:
    merged = []
    total_items = len(next(iter(model_predictions.values()))) if model_predictions else 0

    for index in range(total_items):
        img_path, y_true = items[index]
        row = {
            "path": str(img_path),
            "true_idx": int(y_true),
            "true_label": class_names[int(y_true)],
        }

        for model_name, predictions in model_predictions.items():
            pred_row = predictions[index]
            pred_idx = int(pred_row["y_pred"])
            row[f"{model_name}_pred_idx"] = pred_idx
            row[f"{model_name}_pred_label"] = class_names[pred_idx]
            row[f"{model_name}_confidence"] = f"{float(pred_row['confidence']):.8f}"
            row[f"{model_name}_correct"] = int(pred_row["correct"])

        merged.append(row)

    return merged


def build_pairwise_rows(
    merged_rows: list[dict],
    *,
    reference_model: str,
    candidate_model: str,
) -> tuple[dict, list[dict]]:
    improved = 0
    regressed = 0
    same_prediction = 0
    both_correct = 0
    both_wrong = 0
    changed_rows = []

    ref_correct_key = f"{reference_model}_correct"
    cand_correct_key = f"{candidate_model}_correct"
    ref_pred_key = f"{reference_model}_pred_label"
    cand_pred_key = f"{candidate_model}_pred_label"

    for row in merged_rows:
        ref_correct = int(row[ref_correct_key])
        cand_correct = int(row[cand_correct_key])

        improved += int((not ref_correct) and cand_correct)
        regressed += int(ref_correct and (not cand_correct))
        same_prediction += int(row[ref_pred_key] == row[cand_pred_key])
        both_correct += int(ref_correct and cand_correct)
        both_wrong += int((not ref_correct) and (not cand_correct))

        if ref_correct != cand_correct or row[ref_pred_key] != row[cand_pred_key]:
            changed_rows.append(row)

    summary_row = {
        "reference_model": reference_model,
        "candidate_model": candidate_model,
        "improved_samples": improved,
        "regressed_samples": regressed,
        "net_gain_samples": improved - regressed,
        "same_prediction_samples": same_prediction,
        "both_correct_samples": both_correct,
        "both_wrong_samples": both_wrong,
    }
    return summary_row, changed_rows


def main():
    args = parse_args()
    cfg = resolve_dataset(args.dataset)
    requested_output_dir = args.output_dir or (cfg.artifacts_dir / DEFAULT_OUTPUT_DIRNAME)

    try:
        requested_output_dir.mkdir(parents=True, exist_ok=True)
        output_dir = requested_output_dir
        output_note = ""
    except PermissionError:
        if args.output_dir is not None:
            raise

        output_dir = REPO_ROOT / f"{cfg.run_name}_{DEFAULT_OUTPUT_DIRNAME}"
        output_dir.mkdir(parents=True, exist_ok=True)
        output_note = (
            f"Default output path was not writable, fallback used instead: {output_dir}"
        )

    class_names, items = list_images_with_labels(cfg.test_dir)
    if not items:
        raise RuntimeError(f"No test images found in {cfg.test_dir}")

    specs = build_model_specs(cfg)
    limit = args.max_test_samples
    visible_n = len(items) if limit is None else min(len(items), limit)

    print("Dataset:", cfg.code)
    print("Split root:", cfg.split_root)
    print("Test dir:", cfg.test_dir)
    print("Classes:", class_names)
    print("Test samples used:", visible_n)
    print("Output dir:", output_dir)
    if output_note:
        print("Output note:", output_note)

    summary_rows = []
    model_predictions: dict[str, list[dict]] = {}

    for spec in specs:
        print("\n==============================")
        print("Model:", spec.name)
        print("Path :", spec.path)
        print("Input mode:", spec.input_mode)

        result, rows = evaluate_model(
            spec,
            items,
            num_threads=args.num_threads,
            max_test_samples=limit,
        )

        alt_accuracy = None
        if args.probe_alt_preprocess and result.load_status == "ok" and spec.backend == "tflite":
            alt_accuracy = evaluate_alt_preprocess_accuracy(
                spec,
                items,
                num_threads=args.num_threads,
                max_test_samples=limit,
            )

        summary_row = {
            "model_name": result.name,
            "backend": result.backend,
            "model_path": result.model_path,
            "input_mode": result.input_mode,
            "input_dtype": result.input_dtype,
            "input_quantization": result.input_quantization,
            "accuracy": "" if result.accuracy is None else f"{result.accuracy:.6f}",
            "correct": result.correct,
            "total": result.total,
            "load_status": result.load_status,
            "alt_preprocess_accuracy": "" if alt_accuracy is None else f"{alt_accuracy:.6f}",
            "note": result.note,
        }
        summary_rows.append(summary_row)

        if result.load_status == "ok":
            model_predictions[spec.name] = rows
            print(f"Accuracy: {result.accuracy:.6f} ({result.correct}/{result.total})")
            print("Input dtype:", result.input_dtype)
            print("Input quantization:", result.input_quantization)
            if alt_accuracy is not None:
                print(f"Accuracy with opposite preprocessing: {alt_accuracy:.6f}")
        else:
            print("Status:", result.load_status)
            print("Note  :", result.note)

    summary_path = output_dir / f"{cfg.run_name}_qat_verification_summary.csv"
    write_summary_csv(summary_rows, summary_path)
    print("\nSaved summary:", summary_path)

    if model_predictions:
        merged_rows = merge_sample_rows(class_names, items, model_predictions)
        per_sample_path = output_dir / f"{cfg.run_name}_qat_verification_per_sample.csv"
        write_summary_csv(merged_rows, per_sample_path)
        print("Saved per-sample CSV:", per_sample_path)

        if {"BASELINE_TFLITE_FP32", "QAT_TFLITE_INT8"}.issubset(model_predictions):
            pairwise_summary, changed_rows = build_pairwise_rows(
                merged_rows,
                reference_model="BASELINE_TFLITE_FP32",
                candidate_model="QAT_TFLITE_INT8",
            )
            pairwise_path = output_dir / f"{cfg.run_name}_qat_vs_fp32_pairwise.csv"
            changed_path = output_dir / f"{cfg.run_name}_qat_vs_fp32_changed_cases.csv"
            write_summary_csv([pairwise_summary], pairwise_path)
            write_summary_csv(changed_rows, changed_path)
            print("Saved pairwise CSV:", pairwise_path)
            print("Saved changed-cases CSV:", changed_path)
            print(
                "Pairwise:",
                f"improved={pairwise_summary['improved_samples']},",
                f"regressed={pairwise_summary['regressed_samples']},",
                f"net={pairwise_summary['net_gain_samples']}",
            )


if __name__ == "__main__":
    main()
