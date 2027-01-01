# Preparing the image datasets

The preparation scripts identify exact and near duplicates before splitting the images by class. The repository includes reports and manifests. Download the images from the [original dataset sources](../README.md#dataset-sources) and run the scripts from `data_preparation/`.

```bash
python -m pip install Pillow
```

**Work on copies of the images.** Some scripts move files into quarantine by default. Inspect the paths and set `DRY_RUN = True` where available before reviewing a proposed move. Keep fresh reports separate from the published CSV files.

## Mendeley

1. Place the class directories under `DATASET_mandeley/`. The spelling matches the scripts.
2. Run `python skripta.py` to create `exact_duplicates.csv` and `suspected_near_duplicates.csv`.
3. Review the reports. `python "Mendeley clean copy.py"` reads the exact-duplicate report and moves matching files into quarantine by default. Review suspected near duplicates separately.

## Kaggle

1. Run `python skripta_kaggle.py` on `Original Data_kaggle/` to check for duplicates across the original splits.
2. Prepare a merged working copy grouped by class in `KAGGLE_MERGED_CLEANING/`.
3. Run `python "Kaggle clean copy.py"` to check exact duplicates. This script defaults to a dry run.
4. Review the exact matches before running `python kaggle_near_duplicate.py`. This script uses a difference hash (dHash) and moves matches by default.

## Create the splits

Check both source directories and review the quarantine manifests before running the split script.

```bash
python split_skripta.py
```

The script uses a stratified 70/15/15 split with seed 42. It expects both cleaned datasets and disables overwriting existing output by default.

| Dataset | Output directory | Published split |
|---|---|---|
| Kaggle | `SPLIT_kaggle_clean_70_15_15_seed42/` | [Manifest](kaggle_clean_split_manifest_seed42.csv) |
| Mendeley | `SPLIT_mendeley_clean_70_15_15_seed42/` | [Manifest](mendeley_clean_split_manifest_seed42.csv) |

Compare the generated splits with the manifests, then copy both output directories into [quantization](../quantization/) for [training and evaluation](../quantization/README.md).
