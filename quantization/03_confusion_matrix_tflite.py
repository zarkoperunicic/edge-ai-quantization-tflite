from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from project_paths import resolve_dataset

IMG_SIZE = (224, 224)
_TF = None
_PLT = None
FONT_FAMILY = "DejaVu Sans"
AXIS_LABEL_SIZE = 20
TICK_LABEL_SIZE = 20
CELL_VALUE_SIZE = 20
COLORBAR_TICK_SIZE = 14
CLASS_NAME_SR = {
    "black rot": "Black Rot",
    "esca": "ESCA",
    "healthy": "Healthy",
    "leaf blight": "Leaf Blight",
}
MODEL_NAME_SR = {
    "FP32_TFLITE": "FP32 TFLite",
    "INT8_FULL_PTQ": "INT8 full PTQ",
    "QAT_INT8": "QAT INT8",
}


def get_tf():
    global _TF
    if _TF is None:
        import tensorflow as tf

        _TF = tf
    return _TF


def get_plt():
    global _PLT
    if _PLT is None:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        _PLT = plt
    return _PLT


def build_models(cfg):
    if cfg.code != "B":
        raise ValueError("This script is intended for Dataset B.")

    return [
        ("FP32_TFLITE", cfg.tflite_dir / "dataset_b_baseline_fp32.tflite"),
        ("INT8_FULL_PTQ", cfg.tflite_dir / "dataset_b_baseline_int8_full_ptq.tflite"),
        ("QAT_INT8", cfg.artifacts_dir / "dataset_b_qat_int8.tflite"),
    ]


def list_images_with_labels(test_dir: Path):
    class_names = sorted([p.name for p in test_dir.iterdir() if p.is_dir()])
    cls_to_idx = {cls_name: idx for idx, cls_name in enumerate(class_names)}
    items = []

    for cls_name in class_names:
        for path in sorted((test_dir / cls_name).rglob("*")):
            if path.suffix.lower() in {".jpg", ".jpeg", ".png"}:
                items.append((path, cls_to_idx[cls_name]))

    return class_names, items


def prettify_class_name(name: str) -> str:
    normalized = name.replace("_", " ").strip().lower()
    if normalized in CLASS_NAME_SR:
        return CLASS_NAME_SR[normalized]
    return " ".join(part.capitalize() for part in normalized.split())


def load_image_uint8_like_keras(path: Path) -> np.ndarray:
    tf = get_tf()
    img = tf.io.read_file(str(path))
    img = tf.image.decode_image(img, channels=3, expand_animations=False)
    img = tf.image.resize(img, IMG_SIZE, method="bilinear")
    img = tf.cast(img, tf.float32)
    return img.numpy()


def load_image_preprocessed_qat(path: Path) -> np.ndarray:
    tf = get_tf()
    img = tf.io.read_file(str(path))
    img = tf.image.decode_image(img, channels=3, expand_animations=False)
    img = tf.image.resize(img, IMG_SIZE, method="bilinear")
    img = tf.cast(img, tf.float32)
    img = (img / 127.5) - 1.0
    return img.numpy()


def make_interpreter(model_path: Path):
    tf = get_tf()
    return tf.lite.Interpreter(
        model_path=str(model_path),
        num_threads=4,
        experimental_preserve_all_tensors=False,
    )


def get_loader(model_name: str):
    if model_name == "QAT_INT8":
        return load_image_preprocessed_qat
    return load_image_uint8_like_keras


def collect_predictions(
    interp,
    items,
    model_name: str,
    limit: int | None = None,
):
    input_details = interp.get_input_details()
    output_details = interp.get_output_details()
    image_loader = get_loader(model_name)

    y_true = []
    y_pred = []

    sample_path, _ = items[0]
    sample_input = np.expand_dims(image_loader(sample_path), axis=0).astype(input_details[0]["dtype"])
    interp.resize_tensor_input(input_details[0]["index"], sample_input.shape, strict=False)
    interp.allocate_tensors()

    for i, (img_path, label) in enumerate(items):
        if limit is not None and i >= limit:
            break

        x = np.expand_dims(image_loader(img_path), axis=0).astype(input_details[0]["dtype"])
        interp.set_tensor(input_details[0]["index"], x)
        interp.invoke()
        output = interp.get_tensor(output_details[0]["index"])[0]

        y_true.append(int(label))
        y_pred.append(int(np.argmax(output)))

    return np.array(y_true, dtype=np.int32), np.array(y_pred, dtype=np.int32)


def compute_confusion_matrix(y_true: np.ndarray, y_pred: np.ndarray, num_classes: int) -> np.ndarray:
    tf = get_tf()
    cm = tf.math.confusion_matrix(
        labels=y_true,
        predictions=y_pred,
        num_classes=num_classes,
        dtype=tf.int32,
    )
    return cm.numpy()


def normalize_confusion_matrix(cm: np.ndarray) -> np.ndarray:
    row_sums = cm.sum(axis=1, keepdims=True)
    return np.divide(cm, row_sums, out=np.zeros_like(cm, dtype=np.float64), where=row_sums != 0)


def save_confusion_matrix_csv(cm: np.ndarray, labels, output_path: Path) -> None:
    localized_labels = [prettify_class_name(label) for label in labels]
    header = ",".join(["stvarna/predikovana", *localized_labels])
    lines = [header]

    for label, row in zip(localized_labels, cm):
        row_values = ",".join(str(value) for value in row)
        lines.append(f"{label},{row_values}")

    output_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def plot_confusion_matrix(
    cm: np.ndarray,
    class_names,
    output_path: Path,
    normalize: bool = False,
) -> None:
    plt = get_plt()
    display_labels = [prettify_class_name(name) for name in class_names]
    plt.rcParams["font.family"] = FONT_FAMILY
    fig, ax = plt.subplots(figsize=(8, 8))
    image = ax.imshow(cm, interpolation="nearest", cmap="Blues")

    ax.set(
        xticks=np.arange(len(display_labels)),
        yticks=np.arange(len(display_labels)),
        xticklabels=display_labels,
        yticklabels=display_labels,
        xlabel="Predikovana klasa",
        ylabel="Stvarna klasa",
    )
    ax.xaxis.label.set_size(AXIS_LABEL_SIZE)
    ax.yaxis.label.set_size(AXIS_LABEL_SIZE)
    ax.tick_params(axis="both", labelsize=TICK_LABEL_SIZE)
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right", rotation_mode="anchor")

    threshold = float(cm.max()) / 2.0 if cm.size else 0.0
    value_format = ".2f" if normalize else "d"

    for row in range(cm.shape[0]):
        for col in range(cm.shape[1]):
            ax.text(
                col,
                row,
                format(cm[row, col], value_format),
                ha="center",
                va="center",
                fontsize=CELL_VALUE_SIZE,
                color="white" if cm[row, col] > threshold else "black",
            )

    fig.tight_layout()
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Generate confusion matrices for final Dataset B TFLite models."
    )
    parser.add_argument(
        "--dataset",
        default="B",
        help="Dataset code. Default: B.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Optional number of test samples for a quick dry run.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Optional output directory. Default: artifacts/<dataset>/confusion_matrices.",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    cfg = resolve_dataset(args.dataset)
    class_names, items = list_images_with_labels(cfg.test_dir)
    output_dir = args.output_dir or (cfg.artifacts_dir / "confusion_matrices")
    output_dir.mkdir(parents=True, exist_ok=True)

    print("Dataset:", cfg.code)
    print("Podela skupa:", cfg.split_root)
    print("Klase:", [prettify_class_name(name) for name in class_names])
    print("Broj test uzoraka:", len(items) if args.limit is None else min(len(items), args.limit))
    print("Izlazni direktorijum:", output_dir)

    for model_name, model_path in build_models(cfg):
        print("\n==============================")
        print(f"MODEL: {MODEL_NAME_SR.get(model_name, model_name)}")
        print(f"Putanja: {model_path}")

        if not model_path.exists():
            print("Status: model ne postoji, preskacem.")
            continue

        interp = make_interpreter(model_path)
        y_true, y_pred = collect_predictions(interp, items, model_name, limit=args.limit)

        cm = compute_confusion_matrix(y_true, y_pred, num_classes=len(class_names))
        cm_norm = normalize_confusion_matrix(cm)
        accuracy = float(np.mean(y_true == y_pred)) if len(y_true) else 0.0

        stem = model_name.lower()
        raw_png = output_dir / f"{stem}_dataset_{cfg.code.lower()}_cm.png"
        norm_png = output_dir / f"{stem}_dataset_{cfg.code.lower()}_cm_normalized.png"
        raw_csv = output_dir / f"{stem}_dataset_{cfg.code.lower()}_cm.csv"
        norm_csv = output_dir / f"{stem}_dataset_{cfg.code.lower()}_cm_normalized.csv"

        plot_confusion_matrix(
            cm=cm,
            class_names=class_names,
            output_path=raw_png,
            normalize=False,
        )
        plot_confusion_matrix(
            cm=cm_norm,
            class_names=class_names,
            output_path=norm_png,
            normalize=True,
        )
        save_confusion_matrix_csv(cm, class_names, raw_csv)
        save_confusion_matrix_csv(np.round(cm_norm, 4), class_names, norm_csv)

        print(f"Tacnost: {accuracy:.4f}")
        print(f"Sacuvana sirova matrica: {raw_png.name}")
        print(f"Sacuvana normalizovana matrica: {norm_png.name}")

    print("\nZavrseno.")


if __name__ == "__main__":
    main()
