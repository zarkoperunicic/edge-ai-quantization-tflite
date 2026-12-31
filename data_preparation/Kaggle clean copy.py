from collections import defaultdict
from pathlib import Path
import csv
import hashlib
import re
import shutil

from PIL import Image, ImageOps

DATASET_ROOT = Path("KAGGLE_MERGED_CLEANING")
EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
OUTPUT_CSV = Path("kaggle_merged_exact_duplicates.csv")
QUARANTINE_DIR = Path("quarantine_kaggle_exact_duplicates")
MANIFEST_PATH = Path("moved_kaggle_exact_duplicates_manifest.csv")
DRY_RUN = True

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


def pixel_hash(img: Image.Image) -> str:
    payload = f"{img.width}x{img.height}".encode("utf-8") + img.tobytes()
    return hashlib.sha256(payload).hexdigest()


def extract_raw_class_name(dir_name: str) -> str:
    prefix = f"{DATASET_ROOT.name}_"
    if dir_name.lower().startswith(prefix.lower()):
        return dir_name[len(prefix):]
    return dir_name


def normalize_class_name(name: str) -> str:
    key = re.sub(r"[^a-z0-9]+", " ", name.lower()).strip()
    return CLASS_ALIASES.get(key, name.strip())


def load_records() -> list[dict[str, str]]:
    records: list[dict[str, str]] = []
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
                "pixel_hash": pixel_hash(img),
            })
            loaded += 1
            if loaded % 500 == 0:
                print(f"Obradeno {loaded} slika...")
        except Exception as exc:
            print(f"Greska pri citanju {path}: {exc}")

    print(f"Ukupno ucitano slika: {len(records)}")
    return records


def build_exact_groups(records: list[dict[str, str]]) -> list[list[dict[str, str]]]:
    exact_groups: dict[str, list[dict[str, str]]] = defaultdict(list)
    for record in records:
        exact_groups[record["pixel_hash"]].append(record)

    duplicate_groups = []
    for items in exact_groups.values():
        if len(items) < 2:
            continue
        duplicate_groups.append(sorted(items, key=lambda item: item["path"]))
    return duplicate_groups


def write_report(duplicate_groups: list[list[dict[str, str]]]) -> int:
    duplicate_count = 0

    with open(OUTPUT_CSV, "w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.writer(handle)
        writer.writerow([
            "group_id",
            "class",
            "raw_class",
            "path",
            "status",
        ])

        for group_id, items in enumerate(duplicate_groups, start=1):
            for index, item in enumerate(items):
                status = "keep" if index == 0 else "duplicate"
                if status == "duplicate":
                    duplicate_count += 1

                writer.writerow([
                    group_id,
                    item["class"],
                    item["raw_class"],
                    item["path"],
                    status,
                ])

    print(f"Broj grupa exact duplicates: {len(duplicate_groups)}")
    print(f"Broj redundantnih exact duplicate slika: {duplicate_count}")
    print(f"Izvjestaj sacuvan u: {OUTPUT_CSV}")
    return duplicate_count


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


def quarantine_duplicates(duplicate_groups: list[list[dict[str, str]]]) -> None:
    QUARANTINE_DIR.mkdir(parents=True, exist_ok=True)

    moved = 0
    missing = 0

    with open(MANIFEST_PATH, "w", encoding="utf-8-sig", newline="") as manifest_file:
        manifest_writer = csv.writer(manifest_file)
        manifest_writer.writerow(["original_path", "target_path", "mode"])

        for items in duplicate_groups:
            for item in items[1:]:
                dst = move_duplicate_file(item["path"])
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
    duplicate_groups = build_exact_groups(records)
    write_report(duplicate_groups)
    quarantine_duplicates(duplicate_groups)


if __name__ == "__main__":
    main()
