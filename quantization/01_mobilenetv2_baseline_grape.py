from pathlib import Path
from typing import Any, Mapping, cast
import tensorflow as tf

from project_paths import resolve_dataset

ROOT = Path(__file__).resolve().parent
CFG = resolve_dataset()
DATASET = CFG.code
TRAIN_DIR = CFG.train_dir
VAL_DIR = CFG.val_dir
TEST_DIR = CFG.test_dir
RUN_NAME = CFG.run_name

IMG_SIZE = (224, 224)
BATCH_SIZE = 16
SEED = 42

def count_images_by_class(root: Path):
    counts = {}
    for cls_dir in sorted([p for p in root.iterdir() if p.is_dir()]):
        n = sum(1 for _ in cls_dir.rglob("*") if _.suffix.lower() in [".jpg", ".jpeg", ".png"])
        counts[cls_dir.name] = n
    return counts

print("Dataset:", DATASET)
print("Split root:", CFG.split_root)
print("Train counts:", count_images_by_class(TRAIN_DIR))
print("Val counts  :", count_images_by_class(VAL_DIR))
print("Test counts :", count_images_by_class(TEST_DIR))

train_ds = tf.keras.utils.image_dataset_from_directory(
    TRAIN_DIR,
    labels="inferred",
    label_mode="int",
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    shuffle=True,
    seed=SEED,
)

val_ds = tf.keras.utils.image_dataset_from_directory(
    VAL_DIR,
    labels="inferred",
    label_mode="int",
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    shuffle=False,
)

class_names = train_ds.class_names
num_classes = len(class_names)
print("Classes:", class_names)

test_ds = tf.keras.utils.image_dataset_from_directory(
    TEST_DIR,
    labels="inferred",
    label_mode="int",
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    shuffle=False,
)

AUTOTUNE = tf.data.AUTOTUNE

data_aug = tf.keras.Sequential([
    tf.keras.layers.RandomFlip("horizontal"),
], name="augmentation")

def train_map(x, y):
    x = tf.cast(x, tf.float32)
    x = data_aug(x, training=True)
    return x, y

def eval_map(x, y):
    x = tf.cast(x, tf.float32)
    return x, y

train_ds = train_ds.map(train_map, num_parallel_calls=AUTOTUNE).prefetch(AUTOTUNE)
val_ds   = val_ds.map(eval_map, num_parallel_calls=AUTOTUNE).prefetch(AUTOTUNE)
test_ds  = test_ds.map(eval_map, num_parallel_calls=AUTOTUNE).prefetch(AUTOTUNE)

base_model = tf.keras.applications.MobileNetV2(
    input_shape=IMG_SIZE + (3,),
    include_top=False,
    weights="imagenet"
)
base_model.trainable = False

inputs = tf.keras.Input(shape=IMG_SIZE + (3,))
x = tf.keras.layers.Rescaling(1.0 / 127.5, offset=-1.0, name="preprocess")(inputs)
x = base_model(x, training=False)
x = tf.keras.layers.GlobalAveragePooling2D()(x)
x = tf.keras.layers.Dropout(0.2)(x)
outputs = tf.keras.layers.Dense(num_classes, activation="softmax")(x)

model = tf.keras.Model(inputs, outputs)

model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
    loss=tf.keras.losses.SparseCategoricalCrossentropy(),
    metrics=["accuracy"]
)

OUT_DIR = CFG.artifacts_dir
OUT_DIR.mkdir(parents=True, exist_ok=True)
best_path = OUT_DIR / f"{RUN_NAME}_baseline_best.keras"

EPOCHS_HEAD = 5
callbacks = [
    tf.keras.callbacks.EarlyStopping(
        monitor="val_accuracy",
        patience=2,
        restore_best_weights=True,
    ),
    tf.keras.callbacks.ModelCheckpoint(
        filepath=str(best_path),
        monitor="val_accuracy",
        mode="max",
        save_best_only=True,
        save_weights_only=False,
    ),
]
history1 = model.fit(train_ds, validation_data=val_ds, epochs=EPOCHS_HEAD, callbacks=callbacks)
if best_path.exists():
    model = tf.keras.models.load_model(best_path)

EPOCHS_FT = 0
history2 = None

if EPOCHS_FT > 0:
    backbone = None
    for layer in model.layers:
        if isinstance(layer, tf.keras.Model) and "mobilenetv2" in layer.name.lower():
            backbone = layer
            break

    if backbone is None:
        raise ValueError("MobileNetV2 backbone nije pronađen u učitanom modelu.")

    backbone.trainable = True

    for layer in backbone.layers[:-30]:
        layer.trainable = False

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-5),
        loss=tf.keras.losses.SparseCategoricalCrossentropy(),
        metrics=["accuracy"]
    )

    ft_best_path = OUT_DIR / f"{RUN_NAME}_finetuned_best.keras"

    ft_callbacks = [
        tf.keras.callbacks.EarlyStopping(
            monitor="val_accuracy",
            patience=2,
            restore_best_weights=True,
        ),
        tf.keras.callbacks.ModelCheckpoint(
            filepath=str(ft_best_path),
            monitor="val_accuracy",
            mode="max",
            save_best_only=True,
            save_weights_only=False,
        ),
    ]

    history2 = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=EPOCHS_FT,
        callbacks=ft_callbacks,
    )

    if ft_best_path.exists():
        model = tf.keras.models.load_model(ft_best_path)

eval_results = cast(Mapping[str, Any], model.evaluate(test_ds, return_dict=True))
test_loss = float(eval_results["loss"])
test_acc = float(eval_results.get("accuracy", 0.0))
print(f"TEST accuracy: {test_acc:.4f}")

if EPOCHS_FT > 0:
    model.export(OUT_DIR / f"{RUN_NAME}_finetuned_fp32_savedmodel")
    model.save(OUT_DIR / f"{RUN_NAME}_finetuned_fp32.keras")
else:
    model.export(OUT_DIR / f"{RUN_NAME}_baseline_fp32_savedmodel")
    model.save(OUT_DIR / f"{RUN_NAME}_baseline_fp32.keras")

print("Saved to:", OUT_DIR.resolve())
