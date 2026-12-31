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
    "FP32_TFLITE": "#4C78A8",
    "FP16_PTQ": "#72B7B2",
    "INT8_DYNAMIC": "#E45756",
    "INT8_FULL_PTQ": "#54A24B",
    "QAT_INT8": "#F58518",
}

PLOT_EXCLUDED_MODELS = {"INT8_DYNAMIC"}
PLOT_FIGSIZE = (6.23, 4.35)
ANNOTATION_FONT_SIZE = 12
AXIS_LABEL_FONT_SIZE = 12
TICK_LABEL_FONT_SIZE = 11
LEGEND_FONT_SIZE = 10

LABEL_OFFSETS = {
    "dataset_a": {
        "FP32_TFLITE": (8, 12),
        "FP16_PTQ": (-10, -12),
        "INT8_DYNAMIC": (8, 6),
        "INT8_FULL_PTQ": (8, -18),
    },
    "dataset_b": {
        "FP32_TFLITE": (-2, 10),
        "FP16_PTQ": (-10, -12),
        "INT8_DYNAMIC": (8, 6),
        "INT8_FULL_PTQ": (8, -1),
        "QAT_INT8": (8, 0),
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
        return "da, u strozem okviru"
    if delta_accuracy_pp >= -2.0:
        return "da"
    return "ne"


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
        return "Referentna FP32 varijanta za poredjenje."
    if row.pareto_optimal and row.model_name == "INT8_FULL_PTQ":
        return "Najbrza Pareto varijanta uz mali pad accuracy i malu velicinu modela."
    if row.pareto_optimal and row.model_name == "QAT_INT8":
        return "Pareto varijanta sa najboljim odnosom accuracy i p95 latencije."
    if row.pareto_optimal and row.model_name == "FP16_PTQ":
        return "Pareto varijanta bez pada accuracy, ali sa manjom ustedom memorije."
    if row.p95_ms > baseline_p95_ms * 2:
        return "Dominirana zbog izrazito losije p95 latencije."
    if row.accuracy_pct < baseline_accuracy_pct and row.p95_ms >= baseline_p95_ms:
        return "Dominirana bez jasne prednosti u odnosu na bolje varijante."
    return "Kompromis postoji, ali nije medju najboljim Pareto tackama."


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


def write_csv(rows: list[SummaryRow], output_path: Path) -> None:
    fieldnames = [
        "Varijanta",
        "Accuracy (%)",
        "Razlika u tacnosti (pp)",
        "p95 (ms)",
        "Peak RAM (MB)",
        "Model size (MB)",
        "Zadovoljava kriterijum kvaliteta",
        "Pareto-optimalna",
        "Tumacenje",
    ]
    with output_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {
                    "Varijanta": row.model_label,
                    "Accuracy (%)": f"{row.accuracy_pct:.2f}",
                    "Razlika u tacnosti (pp)": f"{row.delta_accuracy_pp:.2f}",
                    "p95 (ms)": f"{row.p95_ms:.2f}",
                    "Peak RAM (MB)": f"{row.peak_ram_mb:.1f}",
                    "Model size (MB)": f"{row.model_size_mb:.2f}",
                    "Zadovoljava kriterijum kvaliteta": row.quality_label,
                    "Pareto-optimalna": "da" if row.pareto_optimal else "ne",
                    "Tumacenje": row.interpretation,
                }
            )


def markdown_table(rows: list[SummaryRow]) -> str:
    header = (
        "| Varijanta | Accuracy (%) | Razlika u tacnosti (pp) | p95 (ms) | Peak RAM (MB) | "
        "Model size (MB) | Zadovoljava kriterijum kvaliteta | Pareto-optimalna | Tumacenje |"
    )
    separator = (
        "|---|---:|---:|---:|---:|---:|---|---|---|"
    )
    body = []
    for row in rows:
        body.append(
            "| "
            + " | ".join(
                [
                    row.model_label,
                    f"{row.accuracy_pct:.2f}",
                    f"{row.delta_accuracy_pp:.2f}",
                    f"{row.p95_ms:.2f}",
                    f"{row.peak_ram_mb:.1f}",
                    f"{row.model_size_mb:.2f}",
                    row.quality_label,
                    "da" if row.pareto_optimal else "ne",
                    row.interpretation,
                ]
            )
            + " |"
        )
    return "\n".join([header, separator, *body])


def write_markdown(dataset_key: str, rows: list[SummaryRow], output_path: Path) -> None:
    pareto_labels = [row.model_label for row in rows if row.pareto_optimal]
    excluded_labels = [row.model_label for row in rows if row.model_name in PLOT_EXCLUDED_MODELS]
    intro_lines = [
        f"# {DATASET_DISPLAY.get(dataset_key, dataset_key)}",
        "",
        "Vrijednosti u tabeli predstavljaju aritmeticku sredinu preko dostupnih benchmark run-ova.",
        f"Pareto-optimalne varijante (accuracy maks., p95 min.): {', '.join(pareto_labels)}.",
        "Za vizuelni prikaz koristi se grafik p95 latencije u odnosu na Razliku u tacnosti (pp).",
        (
            "Radi bolje citljivosti, iz Pareto grafickog prikaza izostavljena je varijanta "
            f"{', '.join(excluded_labels)}, jer zbog izrazito visoke p95 latencije znacajno "
            "narusava preglednost skale. Ova varijanta je zadrzana u sumarnim tabelama i "
            "tekstualnoj interpretaciji rezultata."
        ),
        (
            "Pored osnovne granice prihvatljivosti od -2 pp, u interpretaciji rezultata "
            "dodatna prednost daje se varijantama koje ostaju i unutar strozeg pozeljnog "
            "okvira od priblizno -1 pp."
        ),
        "",
        markdown_table(rows),
        "",
    ]
    output_path.write_text("\n".join(intro_lines), encoding="utf-8")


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
    plt.rcParams["font.family"] = "DejaVu Sans"
    fig, ax = plt.subplots(figsize=PLOT_FIGSIZE)

    rows_to_plot = get_rows_to_plot(rows)
    pareto_rows = [row for row in rows_to_plot if row.pareto_optimal]
    pareto_rows_sorted = sorted(pareto_rows, key=lambda row: row.p95_ms)

    for row in rows_to_plot:
        ax.scatter(
            row.p95_ms,
            row.delta_accuracy_pp,
            s=120,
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
            fontsize=ANNOTATION_FONT_SIZE,
            ha=horizontal_align,
            va=vertical_align,
        )

    if len(pareto_rows_sorted) >= 2:
        ax.plot(
            [row.p95_ms for row in pareto_rows_sorted],
            [row.delta_accuracy_pp for row in pareto_rows_sorted],
            color="#222222",
            linestyle="--",
            linewidth=1.5,
            zorder=2,
            label="Pareto front",
        )

    ax.axhline(
        y=-2.0,
        color="#7A7A7A",
        linestyle=":",
        linewidth=1.2,
        label="Granica prihvatljivosti (-2 pp)",
    )
    ax.axhline(
        y=-1.0,
        color="#A0A0A0",
        linestyle="-.",
        linewidth=1.2,
        label="Stroži pozeljni okvir (~-1 pp)",
    )

    x_values = [row.p95_ms for row in rows_to_plot]
    y_values = [row.delta_accuracy_pp for row in rows_to_plot]
    y_min = min(min(y_values) - 0.2, -2.2)
    y_max = max(max(y_values) + 0.2, 0.7)

    ax.set_xlim(*x_limits)
    ax.set_ylim(y_min, y_max)
    ax.set_xlabel("p95 latencija (ms)")
    ax.set_ylabel("Razlika u tacnosti (pp)")
    ax.xaxis.label.set_size(AXIS_LABEL_FONT_SIZE)
    ax.yaxis.label.set_size(AXIS_LABEL_FONT_SIZE)
    ax.tick_params(axis="both", labelsize=TICK_LABEL_FONT_SIZE)
    ax.grid(True, linestyle=":", linewidth=0.8, alpha=0.6)
    ax.set_axisbelow(True)
    ax.legend(
        frameon=False,
        loc="lower left",
        bbox_to_anchor=(0.0, 0.08),
        fontsize=LEGEND_FONT_SIZE,
    )

    fig.tight_layout()
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def write_combined_summary(all_rows: dict[str, list[SummaryRow]], output_path: Path) -> None:
    lines = ["# Sumarna analiza kompromisa", ""]
    for dataset_key in sorted(all_rows):
        rows = all_rows[dataset_key]
        best_labels = [row.model_label for row in rows if row.pareto_optimal]
        lines.append(f"## {DATASET_DISPLAY.get(dataset_key, dataset_key)}")
        lines.append("")
        lines.append(
            "Pareto-optimalne varijante prema accuracy i p95 latenciji: "
            + ", ".join(best_labels)
            + "."
        )
        lines.append("")
        lines.append(markdown_table(rows))
        lines.append("")
    output_path.write_text("\n".join(lines), encoding="utf-8")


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
