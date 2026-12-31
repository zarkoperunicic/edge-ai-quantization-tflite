from pathlib import Path
import tensorflow as tf

from project_paths import resolve_dataset


CFG = resolve_dataset()
OUT_DIR = CFG.artifacts_dir
SAVEDMODEL_DIR = OUT_DIR / f"{CFG.run_name}_baseline_fp32_infer_savedmodel"

TFLITE_DIR = CFG.tflite_dir
TFLITE_DIR.mkdir(parents=True, exist_ok=True)

def mb(path: Path) -> float:
    return path.stat().st_size / (1024 * 1024)

converter = tf.lite.TFLiteConverter.from_saved_model(str(SAVEDMODEL_DIR))
converter.optimizations = [tf.lite.Optimize.DEFAULT]
converter.target_spec.supported_types = [tf.float16]
tflite_fp16 = converter.convert()

fp16_path = TFLITE_DIR / f"{CFG.run_name}_baseline_fp16_ptq.tflite"
fp16_path.write_bytes(tflite_fp16)

converter = tf.lite.TFLiteConverter.from_saved_model(str(SAVEDMODEL_DIR))
converter.optimizations = [tf.lite.Optimize.DEFAULT]
# Dynamic-range kvantizacija kvantizuje težine, dok aktivacije ostaju float.
tflite_int8_dyn = converter.convert()

int8_dyn_path = TFLITE_DIR / f"{CFG.run_name}_baseline_int8_dynamic.tflite"
int8_dyn_path.write_bytes(tflite_int8_dyn)

print("Dataset:", CFG.code)
print("Saved:")
print(f" - {fp16_path.name}: {mb(fp16_path):.2f} MB")
print(f" - {int8_dyn_path.name}: {mb(int8_dyn_path):.2f} MB")
print("TFLite folder:", TFLITE_DIR.resolve())
