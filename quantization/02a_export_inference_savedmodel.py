from pathlib import Path
import tensorflow as tf

from project_paths import resolve_dataset


CFG = resolve_dataset()
OUT_DIR = CFG.artifacts_dir
best_path = OUT_DIR / f"{CFG.run_name}_baseline_best.keras"

trained = tf.keras.models.load_model(best_path)

backbone = None
for layer in trained.layers:
    if isinstance(layer, tf.keras.Model) and "mobilenetv2" in layer.name.lower():
        backbone = layer
        break
if backbone is None:
    raise RuntimeError("Ne mogu da nađem MobileNetV2 backbone u učitanom modelu.")

dense_old = None
for layer in reversed(trained.layers):
    if isinstance(layer, tf.keras.layers.Dense):
        dense_old = layer
        break
if dense_old is None:
    raise RuntimeError("Ne mogu da nađem Dense sloj u učitanom modelu.")

num_classes = dense_old.units

# Inference model izbacuje Random* augmentacije iz trening grafa.
inputs = tf.keras.Input(shape=(224, 224, 3), name="input")
x = tf.keras.layers.Lambda(
    tf.keras.applications.mobilenet_v2.preprocess_input,
    name="preprocess"
)(inputs)

x = backbone(x, training=False)
x = tf.keras.layers.GlobalAveragePooling2D(name="gap")(x)

dense_new = tf.keras.layers.Dense(num_classes, activation="softmax", name="pred")
outputs = dense_new(x)

infer_model = tf.keras.Model(inputs, outputs, name="mobilenetv2_grape_infer")

dense_new.set_weights(dense_old.get_weights())

infer_sm_dir = OUT_DIR / f"{CFG.run_name}_baseline_fp32_infer_savedmodel"
infer_model.export(infer_sm_dir)

infer_model.save(OUT_DIR / f"{CFG.run_name}_baseline_fp32_infer.keras")

print("Dataset:", CFG.code)
print("Exported inference SavedModel to:", infer_sm_dir.resolve())
