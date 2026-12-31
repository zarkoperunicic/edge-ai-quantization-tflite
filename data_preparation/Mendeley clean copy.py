from pathlib import Path
from typing import Iterable
import csv
import shutil

CSV_PATH = Path("exact_duplicates.csv")
TARGET_DATASET = "DATASET_mandeley"
TARGET_SCOPE = "within_dataset"
QUARANTINE_DIR = Path("quarantine_exact_duplicates")
MANIFEST_PATH = Path("moved_exact_duplicates_manifest.csv")
DRY_RUN = False


def detect_delimiter(csv_path: Path) -> str:
    sample = csv_path.read_text(encoding="utf-8-sig")[:4096]
    try:
        dialect = csv.Sniffer().sniff(sample, delimiters=",;\t")
        return dialect.delimiter
    except csv.Error:
        if "\t" in sample:
            return "\t"
        return ","


def normalize_csv_path(raw_path: str) -> Path:
    normalized = raw_path.strip().replace("\\", "/")
    return Path(normalized)


def iter_duplicate_rows(csv_path: Path) -> Iterable[dict[str, str]]:
    delimiter = detect_delimiter(csv_path)
    with open(csv_path, "r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle, delimiter=delimiter)
        for row in reader:
            status = row.get("status", "").strip().lower()
            dataset = row.get("dataset", "").strip()
            scope = row.get("group_scope", "").strip()

            if status != "duplicate":
                continue
            if dataset and dataset != TARGET_DATASET:
                continue
            if scope and scope != TARGET_SCOPE:
                continue

            yield row


def move_duplicate_file(row: dict[str, str]) -> Path | None:
    src = normalize_csv_path(row["path"])
    if not src.exists():
        print(f"Ne postoji: {src}")
        return None

    try:
        relative_path = src.relative_to(TARGET_DATASET)
    except ValueError:
        relative_path = Path(src.name)

    dst = QUARANTINE_DIR / relative_path
    dst.parent.mkdir(parents=True, exist_ok=True)

    counter = 1
    unique_dst = dst
    while unique_dst.exists():
        unique_dst = dst.with_name(f"{dst.stem}_{counter}{dst.suffix}")
        counter += 1

    if DRY_RUN:
        print(f"[DRY RUN] {src} -> {unique_dst}")
        return unique_dst

    shutil.move(str(src), str(unique_dst))
    return unique_dst


def main() -> None:
    if not CSV_PATH.exists():
        raise SystemExit(f"Ne postoji CSV fajl: {CSV_PATH}")

    QUARANTINE_DIR.mkdir(parents=True, exist_ok=True)

    moved = 0
    missing = 0

    with open(MANIFEST_PATH, "w", encoding="utf-8-sig", newline="") as manifest_file:
        manifest_writer = csv.writer(manifest_file)
        manifest_writer.writerow(["original_path", "target_path", "mode"])

        for row in iter_duplicate_rows(CSV_PATH):
            dst = move_duplicate_file(row)
            if dst is not None:
                moved += 1
                manifest_writer.writerow([
                    row["path"],
                    str(dst),
                    "dry_run" if DRY_RUN else "moved",
                ])
            else:
                missing += 1

    label = "Za premjestanje" if DRY_RUN else "Premjesteno"
    print(f"{label} fajlova: {moved}")
    print(f"Nedostupnih fajlova: {missing}")
    print(f"Manifest: {MANIFEST_PATH}")
    print(f"DRY_RUN: {DRY_RUN}")


if __name__ == "__main__":
    main()
