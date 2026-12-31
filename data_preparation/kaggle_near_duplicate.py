from collections import defaultdict
from pathlib import Path
import csv
import re
import shutil
from typing import Iterable, cast

from PIL import Image, ImageOps

DATASET_ROOT = Path("KAGGLE_MERGED_CLEANING")
EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
DHASH_THRESHOLD = 0

OUTPUT_CSV = Path("kaggle_merged_near_duplicates.csv")
QUARANTINE_DIR = Path("quarantine_kaggle_near_duplicates")
MANIFEST_PATH = Path("moved_kaggle_near_duplicates_manifest.csv")

DRY_RUN = False

CLASS_ALIASES = {
    "black rot": "Black Rot",
    "esca": "ESCA",
    "healthy": "Healthy",
    "leaf blight": "Leaf Blight",
}


def load_image(path: Path) -> Image.Image:
    with Image.open(path) as img:
        transposed = ImageOps.exif_transpose(img)
        if transposed is None:
            transposed = img.copy()
        return transposed.convert("RGB")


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


def extract_raw_class_name(dir_name: str) -> str:
    prefix = f"{DATASET_ROOT.name}_"
    if dir_name.lower().startswith(prefix.lower()):
        return dir_name[len(prefix):]
    return dir_name


def normalize_class_name(name: str) -> str:
    key = re.sub(r"[^a-z0-9]+", " ", name.lower()).strip()
    return CLASS_ALIASES.get(key, name.strip())


def best_match_type(left: dict[str, object], right: dict[str, object]) -> tuple[int, str]:
    left_dhash = cast(int, left["dhash"])
    left_dhash_flip = cast(int, left["dhash_flip"])
    right_dhash = cast(int, right["dhash"])
    right_dhash_flip = cast(int, right["dhash_flip"])

    distances = {
        "possible_near_duplicate": hamming_distance(left_dhash, right_dhash),
        "possible_flip_duplicate": hamming_distance(left_dhash, right_dhash_flip),
        "possible_flip_duplicate_reverse": hamming_distance(left_dhash_flip, right_dhash),
        "possible_both_flipped_duplicate": hamming_distance(left_dhash_flip, right_dhash_flip),
    }
    match_type, distance = min(distances.items(), key=lambda item: item[1])
    return distance, match_type


def load_records() -> list[dict[str, object]]:
    records: list[dict[str, object]] = []
    loaded = 0

    for path in DATASET_ROOT.rglob("*"):
        if path.suffix.lower() not in EXTS:
            continue

        rel = path.relative_to(DATASET_ROOT)
        parts = rel.parts
        if len(parts) < 2:
            print(f"Preskacem {path}: ne mogu procitati strukturu direktorija.")
            continue

        raw_class = extract_raw_class_name(parts[0])

        try:
            img = load_image(path)
            records.append({
                "path": str(path),
                "raw_class": raw_class,
                "class": normalize_class_name(raw_class),
                "dhash": difference_hash(img, hash_size=8),
                "dhash_flip": difference_hash(ImageOps.mirror(img), hash_size=8),
            })
            loaded += 1
            if loaded % 500 == 0:
                print(f"Obradeno {loaded} slika...")
        except Exception as exc:
            print(f"Greska pri citanju {path}: {exc}")

    print(f"Ukupno ucitano slika: {len(records)}")
    return records


def build_groups(records: list[dict[str, object]]) -> list[list[dict[str, object]]]:
    by_class: dict[str, list[dict[str, object]]] = defaultdict(list)
    for record in records:
        by_class[cast(str, record["class"])].append(record)

    groups: list[list[dict[str, object]]] = []

    for cls, items in sorted(by_class.items()):
        total = len(items)
        print(f"Provjeravam near-duplicate parove za klasu {cls}: {total} slika.")
        neighbors: dict[int, set[int]] = defaultdict(set)

        for left_index in range(total):
            for right_index in range(left_index + 1, total):
                distance, _match_type = best_match_type(items[left_index], items[right_index])
                if distance <= DHASH_THRESHOLD:
                    neighbors[left_index].add(right_index)
                    neighbors[right_index].add(left_index)

        visited: set[int] = set()
        for start_index in sorted(neighbors):
            if start_index in visited:
                continue

            stack = [start_index]
            component: list[dict[str, object]] = []
            while stack:
                current = stack.pop()
                if current in visited:
                    continue

                visited.add(current)
                component.append(items[current])
                for neighbor in sorted(neighbors[current]):
                    if neighbor not in visited:
                        stack.append(neighbor)

            if len(component) > 1:
                groups.append(sorted(component, key=lambda item: cast(str, item["path"])))

    return groups


def write_report(groups: list[list[dict[str, object]]]) -> int:
    redundant_count = 0

    with open(OUTPUT_CSV, "w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.writer(handle)
        writer.writerow([
            "group_id",
            "class",
            "raw_class",
            "path",
            "status",
        ])

        for group_id, items in enumerate(groups, start=1):
            for index, item in enumerate(items):
                status = "keep" if index == 0 else "duplicate"
                if status == "duplicate":
                    redundant_count += 1

                writer.writerow([
                    group_id,
                    item["class"],
                    item["raw_class"],
                    item["path"],
                    status,
                ])

    print(f"Broj grupa near/flip duplicates: {len(groups)}")
    print(f"Broj redundantnih near/flip duplicate slika: {redundant_count}")
    print(f"Izvjestaj sacuvan u: {OUTPUT_CSV}")
    return redundant_count


def move_duplicate_file(path_str: str) -> Path | None:
    src = Path(path_str)
    if not src.exists():
        print(f"Ne postoji: {src}")
        return None

    try:
        relative_path = src.relative_to(DATASET_ROOT)
    except ValueError:
        relative_path = Path(src.name)

    dst = QUARANTINE_DIR / relative_path
    dst.parent.mkdir(parents=True, exist_ok=True)

    unique_dst = dst
    counter = 1
    while unique_dst.exists():
        unique_dst = dst.with_name(f"{dst.stem}_{counter}{dst.suffix}")
        counter += 1

    if DRY_RUN:
        print(f"[DRY RUN] {src} -> {unique_dst}")
        return unique_dst

    shutil.move(str(src), str(unique_dst))
    return unique_dst


def quarantine_duplicates(groups: list[list[dict[str, object]]]) -> None:
    QUARANTINE_DIR.mkdir(parents=True, exist_ok=True)

    moved = 0
    missing = 0

    with open(MANIFEST_PATH, "w", encoding="utf-8-sig", newline="") as manifest_file:
        manifest_writer = csv.writer(manifest_file)
        manifest_writer.writerow(["original_path", "target_path", "mode"])

        for items in groups:
            for item in items[1:]:
                dst = move_duplicate_file(cast(str, item["path"]))
                if dst is None:
                    missing += 1
                    continue

                moved += 1
                manifest_writer.writerow([
                    item["path"],
                    str(dst),
                    "dry_run" if DRY_RUN else "moved",
                ])

    label = "Za premjestanje" if DRY_RUN else "Premjesteno"
    print(f"{label} fajlova: {moved}")
    print(f"Nedostupnih fajlova: {missing}")
    print(f"Manifest: {MANIFEST_PATH}")
    print(f"DRY_RUN: {DRY_RUN}")


def main() -> None:
    if not DATASET_ROOT.exists():
        raise SystemExit(f"Ne postoji dataset root: {DATASET_ROOT}")

    records = load_records()
    groups = build_groups(records)
    write_report(groups)
    quarantine_duplicates(groups)


if __name__ == "__main__":
    main()
