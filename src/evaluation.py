"""Generate readable charts matched to the dark Streamlit theme."""
import os

from .config import ROOT_DIR

os.environ.setdefault("MPLCONFIGDIR", str(ROOT_DIR / ".mplconfig"))

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from .config import FEATURES, RESULTS_DIR, TARGET

BACKGROUND = "#07111f"
PANEL = "#101f33"
TEXT = "#e8f1fb"
MUTED = "#a8bbcf"
GRID = "#34516b"
ACCENT = "#22d3ee"


def _style_axis(axis):
    axis.set_facecolor(PANEL)
    axis.tick_params(colors=MUTED)
    axis.xaxis.label.set_color(TEXT)
    axis.yaxis.label.set_color(TEXT)
    axis.title.set_color(TEXT)
    for spine in axis.spines.values():
        spine.set_color(GRID)
    axis.grid(color=GRID, alpha=0.45, linewidth=0.6)
    axis.set_axisbelow(True)


def _save_figure(figure, filename):
    figure.patch.set_facecolor(BACKGROUND)
    figure.tight_layout()
    figure.savefig(RESULTS_DIR / filename, dpi=170, facecolor=BACKGROUND, bbox_inches="tight")
    plt.close(figure)


def make_plots(frame, metrics):
    """Regenerate dataset and evaluation images without fitting any model."""
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="darkgrid", rc={
        "figure.facecolor": BACKGROUND,
        "axes.facecolor": PANEL,
        "axes.edgecolor": GRID,
        "axes.labelcolor": TEXT,
        "text.color": TEXT,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "grid.color": GRID,
    })

    counts = frame[TARGET].value_counts().sort_index()
    figure, axis = plt.subplots(figsize=(7, 4), facecolor=BACKGROUND)
    axis.bar([f"Oda {room}" for room in counts.index], counts.values, color=ACCENT, width=0.62)
    axis.set(title="Oda başına örnek sayısı", ylabel="Örnek sayısı")
    _style_axis(axis)
    _save_figure(figure, "class_distribution.png")

    melted = frame.melt(
        id_vars=TARGET,
        value_vars=FEATURES,
        var_name="WiFi erişim noktası",
        value_name="RSSI (dBm)",
    )
    figure, axis = plt.subplots(figsize=(11, 5.5), facecolor=BACKGROUND)
    sns.boxplot(
        data=melted,
        x=TARGET,
        y="RSSI (dBm)",
        hue="WiFi erişim noktası",
        showfliers=False,
        ax=axis,
        palette="crest",
    )
    axis.set(title="Odalara ve erişim noktalarına göre RSSI dağılımı", xlabel="Oda", ylabel="RSSI (dBm)")
    tick_labels = [f"Oda {int(label.get_text())}" for label in axis.get_xticklabels()]
    axis.set_xticks(axis.get_xticks(), labels=tick_labels)
    _style_axis(axis)
    legend = axis.legend(title="WiFi", ncol=4, loc="upper center", bbox_to_anchor=(0.5, -0.14), frameon=True)
    if legend:
        legend.get_frame().set_facecolor(PANEL)
        legend.get_frame().set_edgecolor(GRID)
        for text in legend.get_texts():
            text.set_color(TEXT)
        legend.get_title().set_color(TEXT)
    _save_figure(figure, "rssi_distribution.png")

    figure, axis = plt.subplots(figsize=(6.5, 5.5), facecolor=BACKGROUND)
    sns.heatmap(
        metrics["confusion_matrix"],
        annot=True,
        fmt="d",
        cmap="crest",
        cbar_kws={"label": "Örnek sayısı"},
        xticklabels=[f"Oda {room}" for room in range(1, 5)],
        yticklabels=[f"Oda {room}" for room in range(1, 5)],
        annot_kws={"color": TEXT, "fontsize": 11},
        ax=axis,
    )
    axis.set(title="Confusion matrix", xlabel="Tahmin edilen oda", ylabel="Gerçek oda")
    for annotation in axis.texts:
        value = int(annotation.get_text())
        annotation.set_color(BACKGROUND if value < 50 else TEXT)
    _style_axis(axis)
    colorbar = axis.collections[0].colorbar
    colorbar.ax.yaxis.set_tick_params(color=MUTED)
    colorbar.set_label("Örnek sayısı", color=TEXT)
    plt.setp(colorbar.ax.get_yticklabels(), color=MUTED)
    _save_figure(figure, "confusion_matrix.png")

    scores = pd.DataFrame(
        [(item["model"], item["accuracy"], item["macro_f1"]) for item in metrics["metrics"]],
        columns=["Model", "Accuracy", "Macro F1"],
    ).set_index("Model")
    figure, axis = plt.subplots(figsize=(7.5, 4.5), facecolor=BACKGROUND)
    scores.plot(kind="bar", ylim=(0, 1.05), color=["#2389bd", ACCENT], ax=axis, width=0.72)
    axis.set(title="Test kümesi model karşılaştırması", ylabel="Skor", xlabel="")
    axis.tick_params(axis="x", labelrotation=0)
    _style_axis(axis)
    legend = axis.legend(frameon=True)
    if legend:
        legend.get_frame().set_facecolor(PANEL)
        legend.get_frame().set_edgecolor(GRID)
        for text in legend.get_texts():
            text.set_color(TEXT)
    _save_figure(figure, "model_comparison.png")
