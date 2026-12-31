from __future__ import annotations

from pathlib import Path

import tensorflow as tf


IMG_SIZE = (224, 224)
DEFAULT_REP_SAMPLES = 200
DEFAULT_SEED = 42


def rep_suffix(rep_samples: int) -> str:
    return f"rep{rep_samples}"


def explicit_int8_full_ptq_path(tflite_dir: Path, run_name: str, rep_samples: int) -> Path:
    return tflite_dir / f"{run_name}_baseline_int8_full_ptq_{rep_suffix(rep_samples)}.tflite"


def canonical_int8_full_ptq_path(tflite_dir: Path, run_name: str) -> Path:
    return tflite_dir / f"{run_name}_baseline_int8_full_ptq.tflite"


def representative_data_gen(
    train_dir: Path,
    *,
    rep_samples: int = DEFAULT_REP_SAMPLES,
    image_size: tuple[int, int] = IMG_SIZE,
    seed: int = DEFAULT_SEED,
):
    ds = tf.keras.utils.image_dataset_from_directory(
        train_dir,
        labels=None,
        image_size=image_size,
        batch_size=1,
        shuffle=True,
        seed=seed,
    )

    for index, images in enumerate(ds, start=1):
        yield [images]
        if index >= rep_samples:
            break


def convert_savedmodel_to_int8_full_ptq(
    savedmodel_dir: Path,
    train_dir: Path,
    *,
    rep_samples: int = DEFAULT_REP_SAMPLES,
    image_size: tuple[int, int] = IMG_SIZE,
    seed: int = DEFAULT_SEED,
    input_type=tf.float32,
    output_type=tf.float32,
) -> bytes:
    if rep_samples <= 0:
        raise ValueError("rep_samples must be positive.")

    converter = tf.lite.TFLiteConverter.from_saved_model(str(savedmodel_dir))
    converter.optimizations = [tf.lite.Optimize.DEFAULT]
    converter.representative_dataset = lambda: representative_data_gen(
        train_dir,
        rep_samples=rep_samples,
        image_size=image_size,
        seed=seed,
    )
    converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
    converter.inference_input_type = input_type
    converter.inference_output_type = output_type
    return converter.convert()

