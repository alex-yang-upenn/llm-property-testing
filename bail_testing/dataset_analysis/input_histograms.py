from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import numpy as np

from .bail_record import FEATURE_NAMES, BailRecord

SERIES_COLORS = ("#257de0", "#f47230")


def plot_feature_histograms(records_by_dataset_name: dict[str, list[BailRecord]], output_path: Path) -> None:
    figure, panel_axes = plt.subplots(len(FEATURE_NAMES), 1, figsize=(11, 3.2 * len(FEATURE_NAMES)))
    bar_width = 0.8 / len(records_by_dataset_name)

    for panel_axis, panel_name in zip(panel_axes, FEATURE_NAMES):
        for series_index, (dataset_name, records) in enumerate(records_by_dataset_name.items()):
            bar_heights = np.bincount([getattr(record, panel_name) for record in records]) / len(records)
            bar_positions = (
                np.arange(len(bar_heights)) + (series_index - (len(records_by_dataset_name) - 1) / 2) * bar_width
            )
            panel_axis.bar(
                bar_positions,
                bar_heights,
                width=bar_width * 0.9,
                color=SERIES_COLORS[series_index],
                label=f"{dataset_name} (n = {len(records)})",
                linewidth=0,
            )
        panel_axis.set_yscale("log")
        panel_axis.set_ylim(5e-4, 10)
        panel_axis.xaxis.set_major_locator(MaxNLocator(integer=True))
        panel_axis.set_xlabel(f"{panel_name} (value)")
        panel_axis.set_ylabel("fraction of records")
        panel_axis.set_title(panel_name, loc="left", fontsize=12)
        panel_axis.grid(axis="y", alpha=0.3)
        panel_axis.set_axisbelow(True)
        panel_axis.spines[["top", "right"]].set_visible(False)
        panel_axis.legend(frameon=False)
    figure.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=150)
    plt.close(figure)
