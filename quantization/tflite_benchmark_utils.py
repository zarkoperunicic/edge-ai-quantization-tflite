from __future__ import annotations

import os
import time
from pathlib import Path

import numpy as np
import psutil
import tensorflow as tf


IMG_SIZE = (224, 224)


def list_images_with_labels(test_dir: Path):
    class_names = sorted([path.name for path in test_dir.iterdir() if path.is_dir()])
    cls_to_idx = {class_name: index for index, class_name in enumerate(class_names)}
    items = []

    for class_name in class_names:
        for path in (test_dir / class_name).rglob("*"):
            if path.suffix.lower() in {".jpg", ".jpeg", ".png"}:
                items.append((path, cls_to_idx[class_name]))

    return class_names, items


def load_image_uint8_like_keras(path: Path) -> np.ndarray:
    img = tf.io.read_file(str(path))
    img = tf.image.decode_image(img, channels=3, expand_animations=False)
    img = tf.image.resize(img, IMG_SIZE, method="bilinear")
    img = tf.cast(img, tf.float32)
    return img.numpy()


def load_image_preprocessed_qat(path: Path) -> np.ndarray:
    img = tf.io.read_file(str(path))
    img = tf.image.decode_image(img, channels=3, expand_animations=False)
    img = tf.image.resize(img, IMG_SIZE, method="bilinear")
    img = tf.cast(img, tf.float32)
    img = (img / 127.5) - 1.0
    return img.numpy()


def make_interpreter(model_path: Path, *, num_threads: int = 4) -> tf.lite.Interpreter:
    return tf.lite.Interpreter(
        model_path=str(model_path),
        num_threads=num_threads,
        experimental_preserve_all_tensors=False,
    )


def benchmark_latency_and_ram(
    interp: tf.lite.Interpreter,
    sample_input: np.ndarray,
    *,
    warmup: int = 50,
    runs: int = 500,
):
    input_details = interp.get_input_details()
    output_details = interp.get_output_details()

    x = np.expand_dims(sample_input, axis=0).astype(input_details[0]["dtype"])
    interp.resize_tensor_input(input_details[0]["index"], x.shape, strict=False)
    interp.allocate_tensors()

    interp.set_tensor(input_details[0]["index"], x)
    for _ in range(warmup):
        interp.invoke()

    proc = psutil.Process(os.getpid())
    peak_rss = proc.memory_info().rss

    times_ms = []
    for _ in range(runs):
        t0 = time.perf_counter_ns()
        interp.set_tensor(input_details[0]["index"], x)
        interp.invoke()
        _ = interp.get_tensor(output_details[0]["index"])
        t1 = time.perf_counter_ns()
        times_ms.append((t1 - t0) / 1e6)

        rss = proc.memory_info().rss
        if rss > peak_rss:
            peak_rss = rss

    times_ms = np.array(times_ms, dtype=np.float64)
    avg = float(np.mean(times_ms))
    p50 = float(np.percentile(times_ms, 50))
    p95 = float(np.percentile(times_ms, 95))
    ram_peak_mb = float(peak_rss / (1024 * 1024))
    return avg, p50, p95, ram_peak_mb


def evaluate_accuracy(
    interp: tf.lite.Interpreter,
    items,
    *,
    image_loader,
    max_test_samples: int | None = None,
):
    input_details = interp.get_input_details()
    output_details = interp.get_output_details()

    correct = 0
    total = 0

    for index, (img_path, y_true) in enumerate(items):
        if max_test_samples is not None and index >= max_test_samples:
            break

        x = np.expand_dims(image_loader(img_path), axis=0).astype(input_details[0]["dtype"])
        interp.resize_tensor_input(input_details[0]["index"], x.shape, strict=False)
        interp.allocate_tensors()
        interp.set_tensor(input_details[0]["index"], x)
        interp.invoke()
        y_pred = int(np.argmax(interp.get_tensor(output_details[0]["index"])[0]))

        correct += int(y_pred == y_true)
        total += 1

    return float(correct / max(total, 1)), total


def mb(path: Path) -> float:
    return path.stat().st_size / (1024 * 1024)
