from pathlib import Path
import tensorflow as tf

from project_paths import resolve_dataset


B_CFG = resolve_dataset("B")

MODEL_PATH = B_CFG.artifacts_dir / "dataset_b_baseline_fp32.keras"

TRAIN_DIR = B_CFG.train_dir

OUT_DIR = B_CFG.tflite_dir
OUT_DIR.mkdir(parents=True, exist_ok=True)

FP32_TFLITE_PATH = OUT_DIR / "dataset_b_headonly_fp32.tflite"
FP16_TFLITE_PATH = OUT_DIR / "dataset_b_headonly_fp16_ptq.tflite"
INT8_FULL_TFLITE_PATH = OUT_DIR / "dataset_b_headonly_int8_full_ptq.tflite"

IMG_SIZE = (224, 224)
REP_SAMPLES = 200
SEED = 42

print("Dataset: B")
print("Split root:", B_CFG.split_root)
print("Loading model:", MODEL_PATH)
model = tf.keras.models.load_model(MODEL_PATH, compile=False)

converter = tf.lite.TFLiteConverter.from_keras_model(model)
tflite_fp32 = converter.convert()

with open(FP32_TFLITE_PATH, "wb") as f:
    f.write(tflite_fp32)

print("Saved FP32 TFLite:", FP32_TFLITE_PATH)

converter = tf.lite.TFLiteConverter.from_keras_model(model)
converter.optimizations = [tf.lite.Optimize.DEFAULT]
converter.target_spec.supported_types = [tf.float16]
tflite_fp16 = converter.convert()

with open(FP16_TFLITE_PATH, "wb") as f:
    f.write(tflite_fp16)

print("Saved FP16 PTQ TFLite:", FP16_TFLITE_PATH)

# Kod INT8 full PTQ varijante input/output ostaju float32 radi lakše evaluacije,
# dok se interne operacije kvantizuju na INT8.
rep_ds = tf.keras.utils.image_dataset_from_directory(
    TRAIN_DIR,
    labels="inferred",
    label_mode="int",
    image_size=IMG_SIZE,
    batch_size=1,
    shuffle=True,
    seed=SEED,
)

def representative_data_gen():
    count = 0
    for images, _ in rep_ds:
        images = tf.cast(images, tf.float32)
        yield [images]
        count += 1
        if count >= REP_SAMPLES:
            break

converter = tf.lite.TFLiteConverter.from_keras_model(model)
converter.optimizations = [tf.lite.Optimize.DEFAULT]
converter.representative_dataset = representative_data_gen
converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]

tflite_int8_full = converter.convert()

with open(INT8_FULL_TFLITE_PATH, "wb") as f:
    f.write(tflite_int8_full)

print("Saved INT8 full PTQ TFLite:", INT8_FULL_TFLITE_PATH)
print("Done.")
