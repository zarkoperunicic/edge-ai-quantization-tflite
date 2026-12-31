from collections import defaultdict
from itertools import combinations
from pathlib import Path
import csv
import hashlib
import re
from typing import Any, Iterable, Protocol, cast

from PIL import Image, ImageOps

DATASET_ROOTS = [
    Path("DATASET_mandeley"),
]
EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
DHASH_THRESHOLD = 2

CLASS_ALIASES = {
    "black rot": "Black Rot",
    "esca": "ESCA",
    "healthy": "Healthy",
    "leaf blight": "Leaf Blight",
}


class CsvWriter(Protocol):
    def writerow(self, row: Iterable[Any]) -> object:
        ...


def load_image(path: Path) -> Image.Image:
    with Image.open(path) as img:
        transposed = ImageOps.exif_transpose(img)
        if transposed is None:
            transposed = img.copy()
        return transposed.convert("RGB")


def pixel_hash(img: Image.Image) -> str:
    payload = f"{img.width}x{img.height}".encode("utf-8") + img.tobytes()
    return hashlib.sha256(payload).hexdigest()


def difference_hash(img: Image.Image, hash_size: int = 8) -> int:
    resampling = Image.Resampling.LANCZOS
    gray = img.convert("L").resize((hash_size + 1, hash_size), resampling)
    pixels = list(cast(Iterable[int], gray.getdata()))

    value = 0
    row_width = hash_size + 1
    for row in range(hash_size):
        offset = row * row_width
        for col in range(hash_size):
            value <<= 1
            if pixels[offset + col] > pixels[offset + col + 1]:
                value |= 1
    return value


def hamming_distance(left: int, right: int) -> int:
    return (left ^ right).bit_count()


def normalize_class_name(name: str) -> str:
    key = re.sub(r"[^a-z0-9]+", " ", name.lower()).strip()
    return CLASS_ALIASES.get(key, name.strip())


def discover_roots() -> list[Path]:
    roots = [root for root in DATASET_ROOTS if root.exists()]
    if not roots:
        configured = ", ".join(str(root) for root in DATASET_ROOTS)
        raise SystemExit(f"Nisam nasao nijedan dataset root. Provjeri: {configured}")
    return roots


def parse_metadata(root: Path, path: Path) -> dict | None:
    rel = path.relative_to(root)
    parts = rel.parts
    if len(parts) < 2:
        return None

    split_names = {"train", "test", "val", "valid", "validation"}
    split = "-"

    if parts[0].lower() in split_names and len(parts) >= 3:
        split = parts[0]
        raw_class = parts[1]
    else:
        raw_class = parts[0]

    return {
        "dataset": root.name,
        "split": split,
        "raw_class": raw_class,
        "class": normalize_class_name(raw_class),
    }


def load_records(roots: list[Path]) -> list[dict]:
    records = []

    for root in roots:
        print(f"Citam dataset: {root}")
        root_count = 0

        for path in root.rglob("*"):
            if path.suffix.lower() not in EXTS:
                continue

            metadata = parse_metadata(root, path)
            if metadata is None:
                print(f"Preskacem {path}: ne mogu procitati strukturu direktorija.")
                continue

            try:
                img = load_image(path)
                records.append({
                    "path": str(path),
                    "dataset": metadata["dataset"],
                    "split": metadata["split"],
                    "raw_class": metadata["raw_class"],
                    "class": metadata["class"],
                    "pixel_hash": pixel_hash(img),
                    "dhash": difference_hash(img, hash_size=8),
                    "dhash_flip": difference_hash(ImageOps.mirror(img), hash_size=8),
                })
                root_count += 1
                if root_count % 500 == 0:
                    print(f"  {root.name}: obradeno {root_count} slika...")
            except Exception as exc:
                print(f"Greska pri citanju {path}: {exc}")

        print(f"  Ucitano iz {root.name}: {root_count}")

    return records


def write_exact_duplicates(records: list[dict]) -> None:
    exact_groups = defaultdict(list)
    for record in records:
        exact_groups[record["pixel_hash"]].append(record)

    with open("exact_duplicates.csv", "w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.writer(handle)
        writer.writerow([
            "group_id",
            "class",
            "raw_class",
            "dataset",
            "split",
            "path",
            "status",
            "group_scope",
        ])

        group_id = 1
        for items in exact_groups.values():
            if len(items) < 2:
                continue

            datasets = {item["dataset"] for item in items}
            scope = "cross_dataset" if len(datasets) > 1 else "within_dataset"

            for index, item in enumerate(items):
                status = "keep" if index == 0 else "duplicate"
                writer.writerow([
                    group_id,
                    item["class"],
                    item["raw_class"],
                    item["dataset"],
                    item["split"],
                    item["path"],
                    status,
                    scope,
                ])
            group_id += 1


def best_match_type(a: dict, b: dict) -> tuple[int, str]:
    distances = {
        "possible_near_duplicate": hamming_distance(a["dhash"], b["dhash"]),
        "possible_flip_duplicate": hamming_distance(a["dhash"], b["dhash_flip"]),
        "possible_flip_duplicate_reverse": hamming_distance(a["dhash_flip"], b["dhash"]),
        "possible_both_flipped_duplicate": hamming_distance(a["dhash_flip"], b["dhash_flip"]),
    }
    match_type, distance = min(distances.items(), key=lambda item: item[1])
    return distance, match_type


def compare_bucket_pairs(
    cls: str,
    left_items: list[dict],
    right_items: list[dict],
    writer: CsvWriter,
) -> None:
    for left in left_items:
        for right in right_items:
            if left["pixel_hash"] == right["pixel_hash"]:
                continue

            distance, match_type = best_match_type(left, right)
            if distance <= DHASH_THRESHOLD:
                writer.writerow([
                    cls,
                    left["dataset"],
                    left["split"],
                    left["path"],
                    right["dataset"],
                    right["split"],
                    right["path"],
                    distance,
                    match_type,
                ])


def compare_within_bucket(
    cls: str,
    items: list[dict],
    writer: CsvWriter,
) -> None:
    total = len(items)
    for left_index in range(total):
        for right_index in range(left_index + 1, total):
            left = items[left_index]
            right = items[right_index]
            if left["pixel_hash"] == right["pixel_hash"]:
                continue

            distance, match_type = best_match_type(left, right)
            if distance <= DHASH_THRESHOLD:
                writer.writerow([
                    cls,
                    left["dataset"],
                    left["split"],
                    left["path"],
                    right["dataset"],
                    right["split"],
                    right["path"],
                    distance,
                    match_type,
                ])


def write_near_duplicates(records: list[dict]) -> None:
    by_class = defaultdict(list)
    for record in records:
        by_class[record["class"]].append(record)

    with open(
        "suspected_near_duplicates.csv",
        "w",
        newline="",
        encoding="utf-8-sig",
    ) as handle:
        writer = csv.writer(handle)
        writer.writerow([
            "class",
            "dataset_a",
            "split_a",
            "path_a",
            "dataset_b",
            "split_b",
            "path_b",
            "min_distance",
            "type",
        ])

        for cls, items in sorted(by_class.items()):
            dataset_buckets = defaultdict(list)
            for item in items:
                dataset_buckets[item["dataset"]].append(item)

            for dataset_name, bucket in sorted(dataset_buckets.items()):
                print(
                    f"Provjeravam near-duplicate parove za klasu {cls} "
                    f"unutar dataseta {dataset_name}."
                )
                compare_within_bucket(cls, bucket, writer)

            dataset_names = sorted(dataset_buckets)
            if len(dataset_names) >= 2:
                print(f"Provjeravam near-duplicate parove za klasu {cls} izmedu datasetova.")
                for left_name, right_name in combinations(dataset_names, 2):
                    compare_bucket_pairs(
                        cls,
                        dataset_buckets[left_name],
                        dataset_buckets[right_name],
                        writer,
                    )


def main() -> None:
    roots = discover_roots()
    records = load_records(roots)
    print(f"Ukupno ucitano slika: {len(records)}")

    write_exact_duplicates(records)
    write_near_duplicates(records)

    print("Gotovo. Pogledaj fajlove:")
    print(" - exact_duplicates.csv")
    print(" - suspected_near_duplicates.csv")


if __name__ == "__main__":
    main()
