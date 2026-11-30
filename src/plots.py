"""
Report figures (matplotlib) saved to reports/figures/ for the report and slides.
Colours: actual = blue, model = orange, kitchen's current method = aqua, others grey.

    python -m src.plots
"""
import json

import matplotlib


def _in_notebook() -> bool:
    try:
        from IPython import get_ipython
        return get_ipython() is not None
    except ImportError:
        return False


if not _in_notebook():
    matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.ticker import StrMethodFormatter  # noqa: E402

from src import config as C  # noqa: E402

BLUE, ORANGE, AQUA, GREY, INK2 = "#2a78d6", "#eb6834", "#1baf7a", "#c3c2b7", "#52514e"


def apply_style():
    plt.rcParams.update({
        "font.family": ["Segoe UI", "DejaVu Sans", "sans-serif"], "font.size": 10,
        "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
        "grid.color": "#e1e0d9", "axes.axisbelow": True, "axes.titleweight": "bold",
        "axes.titlelocation": "left", "axes.edgecolor": "#c3c2b7", "legend.frameon": False,
        "figure.facecolor": "#fcfcfb", "axes.facecolor": "#fcfcfb", "savefig.facecolor": "#fcfcfb",
        "savefig.dpi": 160, "savefig.bbox": "tight"})


def _save(fig, name):
    C.FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(C.FIGURES_DIR / name)
    plt.close(fig)


def model_comparison(results, best):
    r = results.sort_values("test MAE", ascending=False)
    fig, ax = plt.subplots(figsize=(8, 3.6))
    ax.barh(r["model"], r["test MAE"], height=0.6, color=[BLUE if m == best else GREY for m in r["model"]])
    for y, v in enumerate(r["test MAE"]):
        ax.text(v + r["test MAE"].max() * 0.01, y, f"{v:.0f}", va="center", color=INK2)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("Average error on the test period (plates per meal)")
    ax.set_title("How many plates? Lower is better")
    _save(fig, "01_model_comparison.png")


def forecast_vs_actual(preds):
    preds = preds.assign(date=pd.to_datetime(preds["date"]))
    fig, axes = plt.subplots(3, 1, figsize=(11, 8), sharex=True)
    for ax, meal in zip(axes, C.MEALS):
        p = preds[preds["meal"] == meal]
        ax.plot(p["date"], p[C.TARGET], color=BLUE, lw=1.6, label="Actual plates")
        ax.plot(p["date"], p["forecast"], color=ORANGE, lw=1.6, label="Forecast")
        if p["plates_prepared"].notna().any():
            ax.plot(p["date"], p["plates_prepared"], color=AQUA, lw=1, label="Kitchen's current method")
        ax.set_title(meal.capitalize()); ax.set_ylim(0, None)
        ax.yaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
    axes[0].legend(ncol=3, loc="lower left")
    _save(fig, "02_forecast_vs_actual.png")


def importance(imp):
    imp = imp.sort_values("MAE increase")
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.barh(imp["feature"], imp["MAE increase"].clip(lower=0), color=BLUE, height=0.6)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("Increase in error when the feature is shuffled (plates)")
    ax.set_title("What drives the forecast?")
    _save(fig, "03_feature_importance.png")


def cook_tradeoff(cook):
    q = cook[cook["plan"].str.startswith("Forecast + buffer")]
    fig, ax = plt.subplots(figsize=(7, 4.2))
    ax.plot(q["plates wasted"], q["plates short"], marker="o", color=ORANGE, label="Forecast + buffer")
    for _, r in q.iterrows():
        ax.annotate(r["plan"].split("= ")[1], (r["plates wasted"], r["plates short"]), xytext=(6, 4),
                    textcoords="offset points", color=INK2, fontsize=9)
    cur = cook[cook["plan"].str.startswith("Kitchen")]
    if len(cur):
        ax.scatter(cur["plates wasted"], cur["plates short"], s=70, color=AQUA, zorder=3, label="Current method")
    ax.set_xlim(0, None); ax.set_ylim(0, None)
    ax.xaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
    ax.yaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
    ax.set_xlabel("Plates cooked but not eaten (test period)"); ax.set_ylabel("Plates short")
    ax.set_title("How much to cook: waste vs shortage"); ax.legend()
    _save(fig, "04_cook_tradeoff.png")


def confusion(matrix, title):
    m = np.asarray(matrix)
    fig, ax = plt.subplots(figsize=(4.6, 4))
    cmap = matplotlib.colors.LinearSegmentedColormap.from_list("b", ["#f4f8fe", "#3987e5", "#0d366b"])
    ax.imshow(m, cmap=cmap); ax.grid(False)
    ax.set_xticks(range(3), C.LEVELS); ax.set_yticks(range(3), C.LEVELS)
    ax.set_xlabel("Predicted"); ax.set_ylabel("Actual")
    for i in range(3):
        for j in range(3):
            ax.text(j, i, f"{m[i, j]:,}", ha="center", va="center",
                    color="white" if m[i, j] > m.max() * 0.55 else "#0b0b0b")
    ax.set_title(title)
    _save(fig, "05_staffing_confusion.png")


def tuning(curves):
    if not curves:
        return
    fig, axes = plt.subplots(1, len(curves), figsize=(6 * len(curves), 3.4))
    axes = np.atleast_1d(axes)
    for ax, (name, pts) in zip(axes, curves.items()):
        x = [p["value"] for p in pts]
        ax.plot(x, [p["validation"] for p in pts], marker="o", color=BLUE, label="validation")
        ax.plot(x, [p["training"] for p in pts], marker="o", color=ORANGE, label="training")
        ax.set_title(name); ax.set_ylabel("macro F1"); ax.legend()
    _save(fig, "06_tuning_curves.png")


def make_all_figures():
    apply_style()
    meta = json.loads(C.METADATA_PATH.read_text())
    r = C.REPORTS_DIR
    model_comparison(pd.read_csv(r / "regression_results.csv"), meta["plates_model"]["name"])
    forecast_vs_actual(pd.read_csv(r / "test_predictions.csv"))
    importance(pd.read_csv(r / "feature_importance.csv"))
    cook_tradeoff(pd.read_csv(r / "cook_table.csv"))
    if meta["staffing"].get("available"):
        confusion(meta["staffing"]["confusion"], f"Serving-line staffing ({meta['staffing']['model']})")
    tuning(json.loads((r / "tuning_curves.json").read_text()))


if __name__ == "__main__":
    make_all_figures()
    print("Figures saved to", C.FIGURES_DIR)
