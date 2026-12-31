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
tflite_fp32 = converter.convert()

out_path = TFLITE_DIR / f"{CFG.run_name}_baseline_fp32.tflite"
out_path.write_bytes(tflite_fp32)

print("Dataset:", CFG.code)
print("Saved:", out_path.resolve())
print(f"Size : {mb(out_path):.2f} MB")
