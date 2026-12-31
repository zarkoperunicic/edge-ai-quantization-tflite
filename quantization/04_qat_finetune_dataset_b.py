import os

import numpy as np
os.environ["TF_USE_LEGACY_KERAS"] = "1"

from pathlib import Path
from typing import Any, Mapping, cast

import tensorflow as tf
import tf_keras as keras
import tensorflow_model_optimization as tfmot

from project_paths import resolve_dataset


ROOT = Path(__file__).resolve().parent
B_CFG = resolve_dataset("B")
TRAIN_DIR = B_CFG.train_dir
VAL_DIR = B_CFG.val_dir
TEST_DIR = B_CFG.test_dir

ART_DIR = B_CFG.artifacts_dir
ART_DIR.mkdir(parents=True, exist_ok=True)
WEIGHTS_PATH = ART_DIR / "dataset_b_headonly_fp32_weights.npz"
QAT_BEST_PATH = ART_DIR / "dataset_b_qat_best.keras"
QAT_FINAL_PATH = ART_DIR / "dataset_b_qat_fp32.keras"
QAT_TFLITE_PATH = ART_DIR / "dataset_b_qat_int8.tflite"

IMG_SIZE = (224, 224)
BATCH_SIZE = 16
SEED = 42
QAT_EPOCHS = 5
QAT_LR = 1e-5

AUTOTUNE = tf.data.AUTOTUNE

raw_train_ds = keras.utils.image_dataset_from_directory(
    TRAIN_DIR,
    labels="inferred",
    label_mode="int",
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    shuffle=True,
    seed=SEED,
)

val_ds = cast(tf.data.Dataset, keras.utils.image_dataset_from_directory(
    VAL_DIR,
    labels="inferred",
    label_mode="int",
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    shuffle=False,
))

test_ds = cast(tf.data.Dataset, keras.utils.image_dataset_from_directory(
    TEST_DIR,
    labels="inferred",
    label_mode="int",
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    shuffle=False,
))

class_names = cast(list[str], list(cast(Any, raw_train_ds).class_names))
train_ds = cast(tf.data.Dataset, raw_train_ds)
print("Dataset: B")
print("Split root:", B_CFG.split_root)
print("Classes:", class_names)

data_aug = keras.Sequential([
    keras.layers.RandomFlip("horizontal"),
], name="augmentation")

def train_map(x, y):
    x = tf.cast(x, tf.float32)
    x = data_aug(x, training=True)
    x = (x / 127.5) - 1.0
    return x, y

def eval_map(x, y):
    x = tf.cast(x, tf.float32)
    x = (x / 127.5) - 1.0
    return x, y

train_ds = train_ds.map(train_map, num_parallel_calls=AUTOTUNE).prefetch(AUTOTUNE)
val_ds = val_ds.map(eval_map, num_parallel_calls=AUTOTUNE).prefetch(AUTOTUNE)
test_ds = test_ds.map(eval_map, num_parallel_calls=AUTOTUNE).prefetch(AUTOTUNE)

def build_headonly_model(num_classes: int) -> keras.Model:
    inputs = keras.Input(shape=IMG_SIZE + (3,), name="input_image")

    backbone = keras.applications.MobileNetV2(
        input_tensor=inputs,
        include_top=False,
        weights=cast(Any, None),
    )
    backbone.trainable = False

    x = backbone.output
    x = keras.layers.GlobalAveragePooling2D(name="gap")(x)
    x = keras.layers.Dropout(0.2, name="dropout")(x)
    outputs = keras.layers.Dense(num_classes, activation="softmax", name="classifier")(x)

    return keras.Model(inputs, outputs, name="mobilenetv2_headonly_inline")



num_classes = len(class_names)

print("Loading float weights:", WEIGHTS_PATH)

if not WEIGHTS_PATH.exists():
    raise FileNotFoundError(f"Weights file not found: {WEIGHTS_PATH}")

float_model = build_headonly_model(num_classes)


npz = np.load(WEIGHTS_PATH)
weight_keys = sorted(npz.files, key=lambda x: int(x.replace("arr_", "")))
weight_list = [npz[k] for k in weight_keys]

expected = len(float_model.get_weights())
received = len(weight_list)

print(f"Expected weight arrays: {expected}")
print(f"Loaded weight arrays  : {received}")

if expected != received:
    raise ValueError(
        f"Weight count mismatch: model expects {expected}, file contains {received}"
    )

float_model.set_weights(weight_list)

float_model.compile(
    loss=keras.losses.SparseCategoricalCrossentropy(),
    metrics=["accuracy"],
)

float_eval = cast(
    Mapping[str, Any],
    float_model.evaluate(test_ds, return_dict=True, verbose=cast(Any, 0)),
)
print("Rebuilt float eval:", dict(float_eval))

qat_model = tfmot.quantization.keras.quantize_model(float_model)

qat_model.compile(
    optimizer=keras.optimizers.Adam(learning_rate=QAT_LR),
    loss=keras.losses.SparseCategoricalCrossentropy(),
    metrics=["accuracy"],
)

callbacks = [
    keras.callbacks.EarlyStopping(
        monitor="val_accuracy",
        patience=2,
        restore_best_weights=True,
    ),
]

qat_model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=QAT_EPOCHS,
    callbacks=callbacks,
)


qat_model.compile(
    loss=keras.losses.SparseCategoricalCrossentropy(),
    metrics=["accuracy"],
)

eval_results = cast(
    Mapping[str, Any],
    qat_model.evaluate(test_ds, return_dict=True, verbose=cast(Any, 0)),
)
print("QAT eval_results:", dict(eval_results))
print(f"QAT TEST loss: {float(eval_results['loss']):.4f}")
print(f"QAT TEST accuracy: {float(eval_results.get('accuracy', 0.0)):.4f}")

qat_model.save(QAT_FINAL_PATH)
print("Saved QAT Keras model:", QAT_FINAL_PATH)

# QAT TFLite model zadržava float I/O, a interne operacije su INT8.
converter = tf.lite.TFLiteConverter.from_keras_model(qat_model)
converter.optimizations = [tf.lite.Optimize.DEFAULT]

qat_tflite = converter.convert()

with open(QAT_TFLITE_PATH, "wb") as f:
    f.write(qat_tflite)

print("Saved QAT TFLite model:", QAT_TFLITE_PATH)
print("Done.")
