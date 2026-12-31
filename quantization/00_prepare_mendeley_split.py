from pathlib import Path
import random
import shutil

SEED = 42
TRAIN_RATIO = 0.70
VAL_RATIO = 0.15
TEST_RATIO = 0.15
IMG_EXTS = {".jpg", ".jpeg", ".png"}

ROOT = Path(__file__).resolve().parent
RAW_DIR = ROOT / "Grape Disease" / "DATASET"
OUT_ROOT = ROOT / "SPLIT_mendeley_clean_70_15_15_seed42"

CLASS_MAP = {
    "Black rot": "Black Rot",
    "esca": "ESCA",
    "healthy": "Healthy",
    "leaf blight": "Leaf Blight",
}

assert abs(TRAIN_RATIO + VAL_RATIO + TEST_RATIO - 1.0) < 1e-9

for split_name in ["train", "val", "test"]:
    split_dir = OUT_ROOT / split_name
    if split_dir.exists():
        shutil.rmtree(split_dir)
    split_dir.mkdir(parents=True, exist_ok=True)

rng = random.Random(SEED)

for src_cls_dir in sorted([p for p in RAW_DIR.iterdir() if p.is_dir()]):
    src_name = src_cls_dir.name
    dst_name = CLASS_MAP.get(src_name, src_name)

    files = [p for p in src_cls_dir.iterdir() if p.suffix.lower() in IMG_EXTS]
    rng.shuffle(files)

    n = len(files)
    n_train = int(n * TRAIN_RATIO)
    n_val = int(n * VAL_RATIO)

    split_map = {
        "train": files[:n_train],
        "val": files[n_train:n_train + n_val],
        "test": files[n_train + n_val:],
    }

    print(
        f"{src_name} -> {dst_name}: total={n}, "
        f"train={len(split_map['train'])}, "
        f"val={len(split_map['val'])}, "
        f"test={len(split_map['test'])}"
    )

    for split_name, split_files in split_map.items():
        out_cls = OUT_ROOT / split_name / dst_name
        out_cls.mkdir(parents=True, exist_ok=True)

        for src in split_files:
            shutil.copy2(src, out_cls / src.name)

print("Done:", OUT_ROOT)
