from __future__ import annotations

import argparse
import csv
import re
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt


RUN_FILE_RE = re.compile(
    r"benchmark_(dataset_[ab])_[^\\\/]+_run_(\d+)\.txt$",
    re.IGNORECASE,
)
MODEL_RE = re.compile(r"^MODEL:\s+(.+)$")
FLOAT_RE = re.compile(r"(-?\d+(?:\.\d+)?)")
INT_RE = re.compile(r"\(N=(\d+)\)")

MODEL_DISPLAY = {
    "FP32_TFLITE": "FP32 TFLite",
    "FP16_PTQ": "FP16 PTQ",
    "INT8_DYNAMIC": "INT8 dynamic",
    "INT8_FULL_PTQ": "INT8 full PTQ",
    "QAT_INT8": "QAT INT8",
}

DATASET_DISPLAY = {
    "dataset_a": "Dataset A",
    "dataset_b": "Dataset B",
}

PLOT_COLORS = {
    "FP32_TFLITE": "#526478",
    "FP16_PTQ": "#0072B2",
    "INT8_DYNAMIC": "#A34474",
    "INT8_FULL_PTQ": "#C45211",
    "QAT_INT8": "#007B68",
}

PLOT_EXCLUDED_MODELS = {"INT8_DYNAMIC"}
LABEL_OFFSETS = {
    "dataset_a": {
        "FP32_TFLITE": (8, 9),
        "FP16_PTQ": (-8, -9),
        "INT8_FULL_PTQ": (10, -8),
    },
    "dataset_b": {
        "FP32_TFLITE": (-8, 9),
        "FP16_PTQ": (-8, -9),
        "INT8_FULL_PTQ": (10, 2),
        "QAT_INT8": (10, -2),
    },
}


@dataclass
class RunMetrics:
    model_name: str
    model_size_mb: float
    latency_p95_ms: float
    ram_peak_mb: float
    accuracy: float
    sample_count: int


@dataclass
class SummaryRow:
    dataset_key: str
    model_name: str
    model_label: str
    accuracy_pct: float
    delta_accuracy_pp: float
    p95_ms: float
    peak_ram_mb: float
    model_size_mb: float
    quality_label: str
    pareto_optimal: bool
    interpretation: str


def parse_args():
    parser = argparse.ArgumentParser(
        description="Generate trade-off tables and Pareto charts from benchmark result text files."
    )
    parser.add_argument(
        "--input-dir",
        type=Path,
        default=Path("benchmark_results"),
        help="Directory containing benchmark_dataset_*_run_*.txt files.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("benchmark_results") / "tradeoff_analysis",
        help="Directory where summary tables and Pareto charts will be saved.",
    )
    return parser.parse_args()


def parse_float(line: str, *, from_value: bool = False) -> float:
    search_text = line.split(":", 1)[1] if from_value and ":" in line else line
    matches = FLOAT_RE.findall(search_text)
    if not matches:
        raise ValueError(f"Cannot parse float from line: {line!r}")
    return float(matches[0])


def parse_int(line: str) -> int:
    match = INT_RE.search(line)
    if not match:
        raise ValueError(f"Cannot parse integer from line: {line!r}")
    return int(match.group(1))


def parse_run_file(path: Path) -> tuple[str, int, list[RunMetrics]]:
    name_match = RUN_FILE_RE.search(path.name)
    if not name_match:
        raise ValueError(f"Unexpected benchmark filename: {path.name}")

    dataset_key = name_match.group(1).lower()
    run_index = int(name_match.group(2))
    lines = path.read_text(encoding="utf-8").splitlines()

    metrics: list[RunMetrics] = []
    current_model: str | None = None
    current_size: float | None = None
    current_p95: float | None = None
    current_ram: float | None = None
    current_accuracy: float | None = None
    current_samples: int | None = None

    def flush_current() -> None:
        nonlocal current_model, current_size, current_p95, current_ram, current_accuracy, current_samples
        if current_model is None:
            return
        required = [current_size, current_p95, current_ram, current_accuracy, current_samples]
        if any(value is None for value in required):
            raise ValueError(f"Incomplete metrics for {current_model} in {path}")
        assert current_size is not None
        assert current_p95 is not None
        assert current_ram is not None
        assert current_accuracy is not None
        assert current_samples is not None
        metrics.append(
            RunMetrics(
                model_name=current_model,
                model_size_mb=float(current_size),
                latency_p95_ms=float(current_p95),
                ram_peak_mb=float(current_ram),
                accuracy=float(current_accuracy),
                sample_count=int(current_samples),
            )
        )
        current_model = None
        current_size = None
        current_p95 = None
        current_ram = None
        current_accuracy = None
        current_samples = None

    for raw_line in lines:
        line = raw_line.strip()
        model_match = MODEL_RE.match(line)
        if model_match:
            flush_current()
            current_model = model_match.group(1).strip()
            continue
        if current_model is None:
            continue
        if line.startswith("Size :"):
            current_size = parse_float(line, from_value=True)
        elif line.startswith("Latency p95 :"):
            current_p95 = parse_float(line, from_value=True)
        elif line.startswith("RAM peak"):
            current_ram = parse_float(line, from_value=True)
        elif line.startswith("Test accuracy:"):
            current_accuracy = parse_float(line, from_value=True)
            current_samples = parse_int(line)

    flush_current()
    return dataset_key, run_index, metrics


def load_runs(input_dir: Path) -> dict[str, dict[str, list[RunMetrics]]]:
    grouped: dict[str, dict[str, list[RunMetrics]]] = defaultdict(lambda: defaultdict(list))
    for path in sorted(input_dir.glob("benchmark_dataset_*_run_*.txt")):
        dataset_key, _run_index, metrics = parse_run_file(path)
        for metric in metrics:
            grouped[dataset_key][metric.model_name].append(metric)
    if not grouped:
        raise FileNotFoundError(f"No benchmark run files found in {input_dir}")
    return grouped


def quality_label(delta_accuracy_pp: float) -> str:
    if delta_accuracy_pp >= -1.0:
        return "Yes (preferred)"
    if delta_accuracy_pp >= -2.0:
        return "Yes"
    return "No"


def is_pareto_optimal(rows: list[SummaryRow], current: SummaryRow) -> bool:
    for candidate in rows:
        if candidate.model_name == current.model_name:
            continue
        candidate_no_worse = (
            candidate.accuracy_pct >= current.accuracy_pct
            and candidate.p95_ms <= current.p95_ms
        )
        candidate_strictly_better = (
            candidate.accuracy_pct > current.accuracy_pct
            or candidate.p95_ms < current.p95_ms
        )
        if candidate_no_worse and candidate_strictly_better:
            return False
    return True


def build_interpretation(row: SummaryRow, baseline_accuracy_pct: float, baseline_p95_ms: float) -> str:
    if row.model_name == "FP32_TFLITE":
        return "Reference model for accuracy and latency."
    if row.pareto_optimal and row.model_name == "INT8_FULL_PTQ":
        return "Lowest p95 latency, with a small accuracy loss and a smaller model than FP32."
    if row.pareto_optimal and row.model_name == "QAT_INT8":
        return "Highest accuracy, with p95 latency close to that of full INT8 PTQ."
    if row.pareto_optimal and row.model_name == "FP16_PTQ":
        return "Matches FP32 accuracy but reduces model size less than full INT8 PTQ."
    if row.p95_ms > baseline_p95_ms * 2:
        return "Dominated by FP32, with much higher p95 latency."
    if row.accuracy_pct < baseline_accuracy_pct and row.p95_ms >= baseline_p95_ms:
        return "Less accurate than FP32 with no latency reduction."
    if row.pareto_optimal:
        return "On the Pareto front for accuracy and p95 latency."
    return "Another variant improves one metric without worsening the other."


def summarize_dataset(dataset_key: str, dataset_runs: dict[str, list[RunMetrics]]) -> list[SummaryRow]:
    if "FP32_TFLITE" not in dataset_runs:
        raise ValueError(f"Missing FP32_TFLITE baseline for {dataset_key}")

    baseline_accuracy_pct = float(np.mean([run.accuracy for run in dataset_runs["FP32_TFLITE"]]) * 100.0)
    baseline_p95_ms = float(np.mean([run.latency_p95_ms for run in dataset_runs["FP32_TFLITE"]]))

    rows: list[SummaryRow] = []
    for model_name, runs in dataset_runs.items():
        accuracy_pct = float(np.mean([run.accuracy for run in runs]) * 100.0)
        delta_accuracy_pp = accuracy_pct - baseline_accuracy_pct
        p95_ms = float(np.mean([run.latency_p95_ms for run in runs]))
        peak_ram_mb = float(np.mean([run.ram_peak_mb for run in runs]))
        model_size_mb = float(np.mean([run.model_size_mb for run in runs]))

        rows.append(
            SummaryRow(
                dataset_key=dataset_key,
                model_name=model_name,
                model_label=MODEL_DISPLAY.get(model_name, model_name),
                accuracy_pct=accuracy_pct,
                delta_accuracy_pp=delta_accuracy_pp,
                p95_ms=p95_ms,
                peak_ram_mb=peak_ram_mb,
                model_size_mb=model_size_mb,
                quality_label=quality_label(delta_accuracy_pp),
                pareto_optimal=False,
                interpretation="",
            )
        )

    display_order = {name: index for index, name in enumerate(MODEL_DISPLAY)}
    rows.sort(key=lambda row: display_order.get(row.model_name, 999))

    for index, row in enumerate(rows):
        rows[index].pareto_optimal = is_pareto_optimal(rows, row)
    for index, row in enumerate(rows):
        rows[index].interpretation = build_interpretation(row, baseline_accuracy_pct, baseline_p95_ms)
    return rows


SUMMARY_COLUMNS = (
    "Model variant", "Accuracy (%)", "Accuracy change vs. FP32 (pp)",
    "p95 latency (ms)", "Peak RAM (MB)", "Model size (MB)",
    "Meets accuracy criterion", "Pareto optimal", "Interpretation",
)


def summary_cells(row: SummaryRow) -> tuple[str, ...]:
    return (
        row.model_label,
        f"{row.accuracy_pct:.2f}",
        f"{row.delta_accuracy_pp:.2f}",
        f"{row.p95_ms:.2f}",
        f"{row.peak_ram_mb:.1f}",
        f"{row.model_size_mb:.2f}",
        row.quality_label,
        "Yes" if row.pareto_optimal else "No",
        row.interpretation,
    )


def write_csv(rows: list[SummaryRow], output_path: Path) -> None:
    with output_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(SUMMARY_COLUMNS)
        writer.writerows(summary_cells(row) for row in rows)


def markdown_table(rows: list[SummaryRow]) -> str:
    header = "| " + " | ".join(SUMMARY_COLUMNS) + " |"
    separator = "|---|---:|---:|---:|---:|---:|---|---|---|"
    body = ["| " + " | ".join(summary_cells(row)) + " |" for row in rows]
    return "\n".join([header, separator, *body])


REPORT_NOTES = (
    "Metrics are arithmetic means across benchmark runs. Accuracy changes are relative "
    "to FP32 and expressed in percentage points (pp). An accuracy loss of at most "
    "2 pp is acceptable. A loss of at most 1 pp is preferred.\n\n"
    "The Pareto front maximizes accuracy and minimizes p95 latency. "
    "The charts omit dynamic INT8 because its high latency would compress the horizontal "
    "scale. The tables and Pareto analysis include all variants."
)


def dataset_report(rows: list[SummaryRow]) -> str:
    labels = ", ".join(row.model_label for row in rows if row.pareto_optimal)
    return f"**Pareto-optimal variants** — {labels}\n\n{markdown_table(rows)}\n"


def write_markdown(dataset_key: str, rows: list[SummaryRow], output_path: Path) -> None:
    title = DATASET_DISPLAY.get(dataset_key, dataset_key)
    report = f"# {title}\n\n{REPORT_NOTES}\n\n{dataset_report(rows)}"
    output_path.write_text(report, encoding="utf-8", newline="\n")


def get_label_offset(dataset_key: str, model_name: str) -> tuple[int, int]:
    return LABEL_OFFSETS.get(dataset_key, {}).get(model_name, (8, 6))


def get_label_alignment(offset_x: int, offset_y: int) -> tuple[str, str]:
    horizontal = "right" if offset_x < 0 else "left"
    vertical = "top" if offset_y < 0 else "bottom"
    return horizontal, vertical


def get_rows_to_plot(rows: list[SummaryRow]) -> list[SummaryRow]:
    return [row for row in rows if row.model_name not in PLOT_EXCLUDED_MODELS]


def compute_shared_x_limits(all_rows: dict[str, list[SummaryRow]]) -> tuple[float, float]:
    x_values = [
        row.p95_ms
        for rows in all_rows.values()
        for row in get_rows_to_plot(rows)
    ]
    if not x_values:
        raise ValueError("No rows available for shared plot limits.")
    x_min = min(x_values)
    x_max = max(x_values)
    x_margin = max((x_max - x_min) * 0.08, 0.2)
    return x_min - x_margin, x_max + x_margin


def save_plot(
    dataset_key: str,
    rows: list[SummaryRow],
    output_path: Path,
    x_limits: tuple[float, float],
) -> None:
    fig, ax = plt.subplots(figsize=(8.4, 4.8))
    ax.set_title(
        f"{DATASET_DISPLAY.get(dataset_key, dataset_key)} — Accuracy and latency",
        loc="left", fontsize=15, fontweight="bold", color="#203549", pad=14,
    )

    rows_to_plot = get_rows_to_plot(rows)
    pareto_rows = [row for row in rows_to_plot if row.pareto_optimal]
    pareto_rows_sorted = sorted(pareto_rows, key=lambda row: row.p95_ms)

    for row in rows_to_plot:
        ax.scatter(
            row.p95_ms,
            row.delta_accuracy_pp,
            s=92,
            color=PLOT_COLORS.get(row.model_name, "#4C78A8"),
            edgecolors="black" if row.pareto_optimal else "white",
            linewidths=1.5 if row.pareto_optimal else 0.8,
            zorder=3,
        )
        offset_x, offset_y = get_label_offset(dataset_key, row.model_name)
        horizontal_align, vertical_align = get_label_alignment(offset_x, offset_y)
        ax.annotate(
            row.model_label,
            (row.p95_ms, row.delta_accuracy_pp),
            textcoords="offset points",
            xytext=(offset_x, offset_y),
            fontsize=11,
            color="#203549",
            ha=horizontal_align,
            va=vertical_align,
        )

    if len(pareto_rows_sorted) >= 2:
        ax.plot(
            [row.p95_ms for row in pareto_rows_sorted],
            [row.delta_accuracy_pp for row in pareto_rows_sorted],
            color="#263D54",
            linestyle="--",
            linewidth=1.5,
            zorder=2,
            label="Pareto front",
        )

    ax.axhline(
        -1.0, color="#39776E", linestyle="-.", linewidth=1.4,
        label="Preferred (−1 pp)",
    )
    ax.axhline(
        -2.0, color="#995034", linestyle=":", linewidth=1.8,
        label="Acceptance limit (−2 pp)",
    )

    y_values = [row.delta_accuracy_pp for row in rows_to_plot]
    y_min = min(min(y_values) - 0.2, -2.2)
    y_max = max(max(y_values) + 0.2, 0.8)

    ax.set_xlim(*x_limits)
    ax.set_ylim(y_min, y_max)
    ax.set_xlabel("Mean p95 inference latency (ms)", fontsize=12, labelpad=8)
    ax.set_ylabel("Accuracy change vs. FP32 (pp)", fontsize=12, labelpad=8)
    ax.tick_params(labelsize=10, colors="#394C60", length=0, pad=6)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color("#A9B6C2")
    ax.grid(color="#E1E7ED", linewidth=0.7)
    ax.set_axisbelow(True)
    ax.legend(
        frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.21),
        ncol=3, fontsize=10, handlelength=3,
    )

    fig.tight_layout()
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def write_combined_summary(all_rows: dict[str, list[SummaryRow]], output_path: Path) -> None:
    sections = ["# Accuracy–latency trade-offs", REPORT_NOTES]
    for dataset_key, rows in sorted(all_rows.items()):
        title = DATASET_DISPLAY.get(dataset_key, dataset_key)
        sections.append(f"## {title}\n\n{dataset_report(rows)}".rstrip())
    output_path.write_text("\n\n".join(sections) + "\n", encoding="utf-8", newline="\n")


def main():
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    grouped_runs = load_runs(args.input_dir)
    all_rows: dict[str, list[SummaryRow]] = {}

    for dataset_key, dataset_runs in sorted(grouped_runs.items()):
        rows = summarize_dataset(dataset_key, dataset_runs)
        all_rows[dataset_key] = rows

    shared_x_limits = compute_shared_x_limits(all_rows)

    for dataset_key, rows in sorted(all_rows.items()):

        csv_path = args.output_dir / f"{dataset_key}_tradeoff_summary.csv"
        md_path = args.output_dir / f"{dataset_key}_tradeoff_summary.md"
        png_path = args.output_dir / f"{dataset_key}_pareto_delta_accuracy_vs_p95.png"

        write_csv(rows, csv_path)
        write_markdown(dataset_key, rows, md_path)
        save_plot(dataset_key, rows, png_path, x_limits=shared_x_limits)

        print(f"{DATASET_DISPLAY.get(dataset_key, dataset_key)}:")
        print(f"  CSV : {csv_path}")
        print(f"  MD  : {md_path}")
        print(f"  PNG : {png_path}")

    combined_md = args.output_dir / "tradeoff_summary_all_datasets.md"
    write_combined_summary(all_rows, combined_md)
    print(f"\nCombined summary: {combined_md}")


if __name__ == "__main__":
    main()
