from pathlib import Path
import csv
import hashlib
import math
import random
import re
import shutil
from typing import Any, Iterable, Protocol

DATASETS = [
    {
        "name": "kaggle_clean",
        "source_root": Path("KAGGLE_MERGED_CLEANING"),
        "output_root": Path("SPLIT_kaggle_clean_70_15_15_seed42"),
    },
    {
        "name": "mendeley_clean",
        "source_root": Path("DATASET_mandeley"),
        "output_root": Path("SPLIT_mendeley_clean_70_15_15_seed42"),
    },
]

EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

TRAIN_RATIO = 0.70
VAL_RATIO = 0.15
TEST_RATIO = 0.15

SEED = 42
DRY_RUN = False
OVERWRITE_OUTPUT = False

CLASS_ALIASES = {
    "black rot": "Black Rot",
    "esca": "ESCA",
    "healthy": "Healthy",
    "leaf blight": "Leaf Blight",
}


class CsvWriter(Protocol):
    def writerow(self, row: Iterable[Any]) -> object:
        ...


def extract_raw_class_name(source_root: Path, dir_name: str) -> str:
    prefix = f"{source_root.name}_"
    if dir_name.lower().startswith(prefix.lower()):
        return dir_name[len(prefix):]
    return dir_name


def normalize_class_name(name: str) -> str:
    key = re.sub(r"[^a-z0-9]+", " ", name.lower()).strip()
    return CLASS_ALIASES.get(key, name.strip())


def collect_class_files(source_root: Path) -> dict[str, list[Path]]:
    class_files: dict[str, list[Path]] = {}

    for class_dir in sorted(source_root.iterdir()):
        if not class_dir.is_dir():
            continue

        files = sorted(
            p for p in class_dir.rglob("*")
            if p.is_file() and p.suffix.lower() in EXTS
        )

        if files:
            raw_class = extract_raw_class_name(source_root, class_dir.name)
            class_name = normalize_class_name(raw_class)
            class_files.setdefault(class_name, []).extend(files)

    return {
        class_name: sorted(files)
        for class_name, files in sorted(class_files.items())
    }


def compute_split_counts(n: int) -> tuple[int, int, int]:
    """
    Vraća (train_count, val_count, test_count) tako da zbir bude tačno n.
    Koristi target 70/15/15 i korekciju za zaokruživanje.
    """
    raw_train = n * TRAIN_RATIO
    raw_val = n * VAL_RATIO
    raw_test = n * TEST_RATIO

    train_count = int(math.floor(raw_train))
    val_count = int(math.floor(raw_val))
    test_count = int(math.floor(raw_test))

    used = train_count + val_count + test_count
    remainder = n - used

    fractional_parts = [
        ("train", raw_train - train_count),
        ("val", raw_val - val_count),
        ("test", raw_test - test_count),
    ]
    fractional_parts.sort(key=lambda x: x[1], reverse=True)

    for i in range(remainder):
        split_name = fractional_parts[i % 3][0]
        if split_name == "train":
            train_count += 1
        elif split_name == "val":
            val_count += 1
        else:
            test_count += 1

    assert train_count + val_count + test_count == n
    return train_count, val_count, test_count


def split_files(files: list[Path], rng: random.Random) -> tuple[list[Path], list[Path], list[Path]]:
    shuffled = files[:]
    rng.shuffle(shuffled)

    train_count, val_count, test_count = compute_split_counts(len(shuffled))

    train_files = shuffled[:train_count]
    val_files = shuffled[train_count:train_count + val_count]
    test_files = shuffled[train_count + val_count:train_count + val_count + test_count]

    assert len(train_files) + len(val_files) + len(test_files) == len(shuffled)
    return train_files, val_files, test_files


def build_class_rng(dataset_name: str, class_name: str) -> random.Random:
    seed_input = f"{SEED}:{dataset_name}:{class_name}"
    seed_value = int(hashlib.sha256(seed_input.encode("utf-8")).hexdigest(), 16)
    return random.Random(seed_value)


def safe_prepare_output_root(output_root: Path) -> None:
    if output_root.exists():
        if OVERWRITE_OUTPUT:
            shutil.rmtree(output_root)
        else:
            raise SystemExit(
                f"Output folder već postoji: {output_root}\n"
                f"Postavi OVERWRITE_OUTPUT = True ako želiš da ga obrišeš i napraviš ponovo."
            )


def copy_split_files(
    dataset_name: str,
    output_root: Path,
    split_name: str,
    class_name: str,
    files: list[Path],
    manifest_writer: CsvWriter,
    planned_targets: set[Path],
) -> int:
    copied = 0
    dst_dir = output_root / split_name / class_name

    if not DRY_RUN:
        dst_dir.mkdir(parents=True, exist_ok=True)

    for src in files:
        dst = dst_dir / src.name

        # Ako se isto ime ponovi unutar iste klase i splita, dodaje se stabilan prefiks.
        unique_dst = dst
        counter = 1
        while unique_dst in planned_targets or (not DRY_RUN and unique_dst.exists()):
            unique_dst = dst.with_name(f"{dst.stem}_{counter}{dst.suffix}")
            counter += 1

        planned_targets.add(unique_dst)

        manifest_writer.writerow([
            dataset_name,
            split_name,
            class_name,
            str(src),
            str(unique_dst),
            "dry_run" if DRY_RUN else "copied",
        ])

        if DRY_RUN:
            copied += 1
            continue

        shutil.copy2(src, unique_dst)
        copied += 1

    return copied


def write_summary(summary_path: Path, rows: list[list[object]]) -> None:
    with open(summary_path, "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([
            "dataset",
            "class",
            "total",
            "train",
            "val",
            "test",
        ])
        writer.writerows(rows)


def process_dataset(config: dict[str, Path | str]) -> None:
    dataset_name = str(config["name"])
    source_root = Path(config["source_root"])
    output_root = Path(config["output_root"])

    if not source_root.exists():
        raise SystemExit(f"Ne postoji source root: {source_root}")

    class_files = collect_class_files(source_root)
    if not class_files:
        raise SystemExit(f"Nijesu pronađene klase/slike u: {source_root}")

    print(f"\n=== Dataset: {dataset_name} ===")
    print(f"Source: {source_root}")
    print(f"Output: {output_root}")

    if not DRY_RUN:
        safe_prepare_output_root(output_root)

    manifest_path = Path(f"{dataset_name}_split_manifest_seed{SEED}.csv")
    summary_path = Path(f"{dataset_name}_split_summary_seed{SEED}.csv")

    summary_rows: list[list[object]] = []
    planned_targets: set[Path] = set()

    total_train = 0
    total_val = 0
    total_test = 0
    total_all = 0

    with open(manifest_path, "w", encoding="utf-8-sig", newline="") as manifest_file:
        manifest_writer = csv.writer(manifest_file)
        manifest_writer.writerow([
            "dataset",
            "split",
            "class",
            "source_path",
            "target_path",
            "mode",
        ])

        for class_name, files in sorted(class_files.items()):
            rng = build_class_rng(dataset_name, class_name)
            train_files, val_files, test_files = split_files(files, rng)

            n_total = len(files)
            n_train = len(train_files)
            n_val = len(val_files)
            n_test = len(test_files)

            total_all += n_total
            total_train += n_train
            total_val += n_val
            total_test += n_test

            summary_rows.append([
                dataset_name,
                class_name,
                n_total,
                n_train,
                n_val,
                n_test,
            ])

            print(
                f"{class_name}: total={n_total}, "
                f"train={n_train}, val={n_val}, test={n_test}"
            )

            copy_split_files(dataset_name, output_root, "train", class_name, train_files, manifest_writer, planned_targets)
            copy_split_files(dataset_name, output_root, "val", class_name, val_files, manifest_writer, planned_targets)
            copy_split_files(dataset_name, output_root, "test", class_name, test_files, manifest_writer, planned_targets)

    write_summary(summary_path, summary_rows)

    print(
        f"UKUPNO -> total={total_all}, train={total_train}, "
        f"val={total_val}, test={total_test}"
    )
    print(f"Manifest: {manifest_path}")
    print(f"Summary: {summary_path}")
    print(f"DRY_RUN: {DRY_RUN}")


def main() -> None:
    ratio_sum = TRAIN_RATIO + VAL_RATIO + TEST_RATIO
    if abs(ratio_sum - 1.0) > 1e-9:
        raise SystemExit("TRAIN_RATIO + VAL_RATIO + TEST_RATIO mora biti 1.0")

    for config in DATASETS:
        process_dataset(config)


if __name__ == "__main__":
    main()
