from pathlib import Path
import numpy as np
import tensorflow as tf

from project_paths import resolve_dataset


B_CFG = resolve_dataset("B")
ART_DIR = B_CFG.artifacts_dir

MODEL_PATH = ART_DIR / "dataset_b_baseline_fp32.keras"
WEIGHTS_NPZ_PATH = ART_DIR / "dataset_b_headonly_fp32_weights.npz"

model = tf.keras.models.load_model(MODEL_PATH, compile=False)
weights = model.get_weights()

np.savez(WEIGHTS_NPZ_PATH, *weights)

print("Split root:", B_CFG.split_root)
print("Saved NumPy weights to:", WEIGHTS_NPZ_PATH)
print("Number of arrays:", len(weights))
