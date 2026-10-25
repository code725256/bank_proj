"""Figures for the report and the presentation (docs/figures/*.png).

Reads the saved reports and models; retrains nothing. Run after
``train_models.py`` and ``evaluate_system.py``:

    python ml/experiment/make_figures.py
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from sklearn.metrics import precision_recall_curve  # noqa: E402

EXPERIMENT_ROOT = Path(__file__).resolve().parent
PROJECT_ROOT = EXPERIMENT_ROOT.parents[1]
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(EXPERIMENT_ROOT))

from server.fraud_engine import FEATURE_LABELS  # noqa: E402
from train_models import (  # noqa: E402
    DEFAULT_DATASET,
    TARGET,
    load_and_validate_dataset,
    stratified_train_validation_test_split,
)

REPORTS = EXPERIMENT_ROOT / "reports"
MODELS = EXPERIMENT_ROOT / "models"

# Reference palette (light mode), categorical slots 1-4 in their fixed order;
# models are also named in the legend, so colour is never the only cue.
# Status colours are reserved for risk.
SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK_2 = "#52514e"
GRID = "#e1e0d9"
AXIS = "#c3c2b7"
SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100"]
STATUS = {"LOW": "#0ca30c", "MEDIUM": "#fab219", "HIGH": "#d03b3b"}
BLUES = ["#cde2fb", "#86b6ef", "#3987e5", "#1c5cab", "#0d366b"]

MODEL_NAMES = {
    "logistic_regression": "Logistic Regression",
    "random_forest": "Random Forest",
    "hist_gradient_boosting": "HistGradientBoosting",
    "lightgbm": "LightGBM",
}


def style() -> None:
    plt.rcParams.update(
        {
            "figure.facecolor": SURFACE,
            "axes.facecolor": SURFACE,
            "savefig.facecolor": SURFACE,
            "axes.edgecolor": AXIS,
            "axes.labelcolor": INK_2,
            "axes.titlecolor": INK,
            "axes.titlesize": 13,
            "axes.titleweight": "bold",
            "axes.titlelocation": "left",
            "axes.titlepad": 22,
            "axes.labelsize": 10,
            "axes.grid": True,
            "axes.axisbelow": True,
            "grid.color": GRID,
            "grid.linewidth": 0.8,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "xtick.color": INK_2,
            "ytick.color": INK_2,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
            "legend.frameon": False,
            "legend.fontsize": 9,
            "font.family": "DejaVu Sans",
            "figure.dpi": 110,
        }
    )


def heading(ax, title: str, text: str) -> None:
    """Title and subtitle anchored to the figure's left edge, not the axes."""
    fig = ax.figure
    fig.text(0.012, 0.975, title, ha="left", va="top", fontsize=13, fontweight="bold", color=INK)
    fig.text(0.012, 0.975 - 0.32 / fig.get_figheight(), text, ha="left", va="top", fontsize=9, color=INK_2)
    fig._heading_inches = 0.75  # reserved by save()


def save(fig, out: Path, name: str) -> None:
    top = 1 - getattr(fig, "_heading_inches", 0) / fig.get_figheight()
    fig.tight_layout(rect=(0, 0, 1, top))
    fig.savefig(out / name, dpi=160)
    plt.close(fig)
    print(f"  {name}")


def load(name: str) -> dict:
    return json.loads((REPORTS / name).read_text(encoding="utf-8"))


def hbar(ax, labels, values, color, fmt="{:.3f}"):
    positions = np.arange(len(labels))[::-1]
    ax.barh(positions, values, color=color, height=0.62, edgecolor=SURFACE, linewidth=2)
    ax.set_yticks(positions, labels)
    ax.grid(axis="y", visible=False)
    for y, value in zip(positions, values):
        ax.text(value, y, " " + fmt.format(value).replace(",", " "), va="center", color=INK, fontsize=8.5)
    ax.set_xlim(0, max(values) * 1.18)


# ------------------------------------------------------------------ figures
def class_balance(out: Path, analysis: dict) -> None:
    classes = analysis["class_distribution_after_deduplication"]
    fig, ax = plt.subplots(figsize=(8, 2.6))
    hbar(ax, ["Non-Fraud", "Fraud"], [classes["normal"], classes["fraud"]], SERIES[0], fmt="{:,.0f}")
    ax.patches[1].set_color(SERIES[1])
    heading(ax, "Дисбаланс классов: 1 мошенническая операция на ~600", f"ULB Credit Card Fraud после удаления дубликатов · fraud = {classes['fraud_percent']:.3f} %")
    ax.set_xlabel("Операций")
    save(fig, out, "01_class_balance.png")


def amount_by_class(out: Path, data) -> None:
    fig, ax = plt.subplots(figsize=(8, 4))
    for label, name, color in ((0, "Non-Fraud", SERIES[0]), (1, "Fraud", SERIES[1])):
        values = np.sort(data.loc[data[TARGET] == label, "Amount"].to_numpy() + 1)
        share = np.arange(1, len(values) + 1) / len(values)
        median = np.median(values) - 1
        ax.plot(values, share, color=color, linewidth=2, label=f"{name} · медиана {median:.2f}")
    ax.set_xscale("log")
    ax.set_xlabel("Amount + 1 (логарифмическая шкала)")
    ax.set_ylabel("Доля операций не больше суммы")
    heading(ax, "Мошеннические операции чаще мелкие, но с длинным хвостом", "Эмпирическая функция распределения суммы по классам")
    ax.legend(loc="lower right")
    save(fig, out, "02_amount_by_class.png")


def correlations(out: Path, analysis: dict) -> None:
    items = list(analysis["top_absolute_correlations_with_class"].items())[:10]
    fig, ax = plt.subplots(figsize=(8, 4))
    hbar(ax, [k for k, _ in items], [v for _, v in items], SERIES[0])
    heading(ax, "Признаки, сильнее всего связанные с мошенничеством", "|корреляция| с Class, топ-10 · V1–V28 — анонимные PCA-компоненты")
    save(fig, out, "03_top_correlations.png")


def model_metrics(out: Path, comparison: dict) -> None:
    metrics = [("precision_fraud", "Precision"), ("recall_fraud", "Recall"), ("f1_fraud", "F1"),
               ("pr_auc_average_precision", "PR-AUC"), ("roc_auc", "ROC-AUC")]
    fig, ax = plt.subplots(figsize=(9.5, 4.2))
    width = 0.2
    x = np.arange(len(metrics))
    for index, (model, name) in enumerate(MODEL_NAMES.items()):
        test = comparison["models"][model]["test"]
        values = [test[key] for key, _ in metrics]
        best = model == comparison["best_model_selection"]["best_model"]
        bars = ax.bar(x + (index - (len(MODEL_NAMES) - 1) / 2) * width, values, width, color=SERIES[index], edgecolor=SURFACE,
                      linewidth=2, label=name + (" ★ выбрана" if best else ""))
        if best:
            for bar, value in zip(bars, values):
                ax.text(bar.get_x() + bar.get_width() / 2, value, f"{value:.2f}", ha="center",
                        va="bottom", fontsize=8, color=INK)
    ax.set_xticks(x, [label for _, label in metrics])
    ax.set_ylim(0, 1.08)
    ax.grid(axis="x", visible=False)
    heading(ax, "Сравнение моделей на независимом test (класс Fraud)", "56 746 операций, 95 fraud · порог каждой модели подобран на validation")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=len(MODEL_NAMES))
    save(fig, out, "04_model_metrics.png")


def pr_curves(out: Path, comparison: dict, X_test, y_test) -> None:
    fig, ax = plt.subplots(figsize=(7, 5))
    for index, (model, name) in enumerate(MODEL_NAMES.items()):
        path = MODELS / f"{model}.joblib"
        if not path.is_file():
            continue
        bundle = joblib.load(path)
        probability = bundle["model"].predict_proba(X_test)[:, 1]
        precision, recall, _ = precision_recall_curve(y_test, probability)
        pr_auc = comparison["models"][model]["test"]["pr_auc_average_precision"]
        ax.plot(recall, precision, color=SERIES[index], linewidth=2, label=f"{name} (PR-AUC {pr_auc:.3f})")
        test = comparison["models"][model]["test"]
        ax.plot(test["recall_fraud"], test["precision_fraud"], "o", markersize=8, color=SERIES[index],
                markeredgecolor=SURFACE, markeredgewidth=2)
    ax.set_xlabel("Recall (доля найденного мошенничества)")
    ax.set_ylabel("Precision (доля верных тревог)")
    ax.set_xlim(0, 1.01)
    ax.set_ylim(0, 1.03)
    heading(ax, "Precision–Recall на test", "Точка — рабочий порог модели, выбранный на validation")
    ax.legend(loc="lower left")
    save(fig, out, "05_pr_curves.png")


def confusion(out: Path, comparison: dict) -> None:
    fig, axes = plt.subplots(1, len(MODEL_NAMES), figsize=(14, 4.1))
    for ax, (model, name) in zip(axes, MODEL_NAMES.items()):
        test = comparison["models"][model]["test"]
        cells = [["TN", test["true_negative"]], ["FP", test["false_positive"]],
                 ["FN", test["false_negative"]], ["TP", test["true_positive"]]]
        grid = np.log10(np.array([c[1] for c in cells], dtype=float).reshape(2, 2) + 1)
        ax.imshow(grid, cmap=matplotlib.colors.ListedColormap(BLUES), vmin=0, vmax=grid.max())
        for i, (label, value) in enumerate(cells):
            r, c = divmod(i, 2)
            dark = grid[r, c] > grid.max() * 0.55
            ax.text(c, r, f"{label}\n{value:,}".replace(",", " "), ha="center", va="center", fontsize=10,
                    color="#ffffff" if dark else INK, fontweight="bold")
        ax.set_xticks([0, 1], ["Non-Fraud", "Fraud"])
        ax.set_yticks([0, 1], ["Non-Fraud", "Fraud"])
        ax.set_xlabel("Предсказано")
        ax.set_ylabel("Факт")
        ax.grid(False)
        ax.set_title(name + (" ★" if model == comparison["best_model_selection"]["best_model"] else ""),
                     fontsize=11)
    heading(axes[0], "Confusion matrix на test", "Строки — факт, столбцы — предсказание · цвет по log-шкале числа операций")
    save(fig, out, "06_confusion_matrices.png")


def shap_ulb(out: Path, shap_report: dict) -> None:
    if shap_report.get("status") != "created":
        return
    items = shap_report["importance"][:10]
    fig, ax = plt.subplots(figsize=(8, 4))
    hbar(ax, [i["feature"] for i in items], [i["mean_absolute_shap"] for i in items], SERIES[0])
    heading(ax, "Global SHAP лучшей модели на ULB — признаки анонимны", f"mean |SHAP| в лог-шансах, {MODEL_NAMES.get(shap_report.get('model_name'), shap_report.get('model_name'))} · вклад виден, смысл для специалиста — нет")
    save(fig, out, "07_shap_ulb.png")


def shap_behavior(out: Path) -> None:
    metrics = json.loads((PROJECT_ROOT / "models" / "behavior_fraud_model.metrics.json").read_text(encoding="utf-8"))
    items = metrics["importance"][:10]
    fig, ax = plt.subplots(figsize=(9, 4.4))
    hbar(ax, [FEATURE_LABELS.get(i["feature"], i["feature"]) for i in items],
         [i["importance"] for i in items], SERIES[2])
    heading(ax, "Global SHAP рабочей модели — признаки понятны специалисту", f"доля mean |SHAP|, {metrics['selected_model']} ({metrics['version']})")
    save(fig, out, "08_shap_behavior.png")


def escalation(out: Path, evaluation: dict) -> None:
    data = evaluation.get("escalation")
    if not data:
        return
    fig, ax = plt.subplots(figsize=(9, 4.4))
    ax.axhspan(0, 30.5, color=STATUS["LOW"], alpha=0.07, linewidth=0)
    ax.axhspan(30.5, 70.5, color=STATUS["MEDIUM"], alpha=0.10, linewidth=0)
    ax.axhspan(70.5, 102, color=STATUS["HIGH"], alpha=0.08, linewidth=0)
    for y, text in ((15, "LOW"), (50, "MEDIUM"), (86, "HIGH")):
        ax.text(1.005, y / 102, text, transform=ax.transAxes, color=INK_2, fontsize=8, va="center")
    series = (
        ("velocity_scores_1000_each", "Серия переводов по 1 000 ₸", 0, data["rule_thresholds"]["velocity_block_at_transfer"]),
        ("fan_in_scores_3000_from_new_senders", "Сборщик: новые отправители по 3 000 ₸", 1, data["rule_thresholds"]["fan_in_review_from_sender"]),
    )
    for key, label, index, rule_at in series:
        scores = data[key]
        steps = np.arange(1, len(scores) + 1)
        ax.plot(steps, scores, color=SERIES[index], linewidth=2, marker="o", markersize=6,
                markeredgecolor=SURFACE, markeredgewidth=2, label=label)
        ax.plot(rule_at, scores[rule_at - 1], marker="s", markersize=10, color=SERIES[index],
                markeredgecolor=INK, markeredgewidth=1.2)
    ax.plot([], [], "s", color=SURFACE, markeredgecolor=INK, markersize=9, label="здесь срабатывает правило")
    ax.set_ylim(0, 102)
    ax.set_xlabel("Номер операции в схеме")
    ax.set_ylabel("Risk Score модели")
    heading(ax, "Модель и правила дополняют друг друга", "Автоблокировка отключена: правило ловит схему на пороге, модель — когда схема набирает силу")
    ax.legend(loc="center right")
    save(fig, out, "09_escalation.png")


def batch_ranking(out: Path, evaluation: dict) -> None:
    batch = evaluation.get("batch_1000")
    if not batch:
        return
    precision = batch["precision_at_top"]
    keys = list(precision)
    fig, ax = plt.subplots(figsize=(8, 3.4))
    values = [precision[k] for k in keys]
    ax.bar(range(len(keys)), values, color=SERIES[0], edgecolor=SURFACE, linewidth=2, width=0.6)
    for i, value in enumerate(values):
        ax.text(i, value, f"{value:.2f}", ha="center", va="bottom", fontsize=9, color=INK)
    base = batch["fraud_in_file"] / batch["summary"]["analyzed"]
    ax.axhline(base, color=INK_2, linewidth=1, linestyle="--")
    ax.text(len(keys) - 0.5, base, f"доля fraud в файле {base:.0%}", ha="right", va="bottom", color=INK_2, fontsize=8)
    ax.set_xticks(range(len(keys)), [f"топ-{k}" for k in keys])
    ax.set_ylim(0, 1.12)
    ax.grid(axis="x", visible=False)
    heading(ax, "Пакетный режим: верх списка — почти только мошенничество", "1 000 новых размеченных операций через /admin-api/fraud/batch · доля fraud в топ-N")
    save(fig, out, "10_batch_precision_at_top.png")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "docs" / "figures")
    args = parser.parse_args()
    out = args.output_dir
    out.mkdir(parents=True, exist_ok=True)
    style()

    analysis = load("dataset_analysis.json")
    comparison = load("model_comparison.json")
    print(f"Figures -> {out}")
    class_balance(out, analysis)
    correlations(out, analysis)
    model_metrics(out, comparison)
    confusion(out, comparison)
    shap_ulb(out, load("shap_global_importance.json"))
    shap_behavior(out)
    if (REPORTS / "system_evaluation.json").is_file():
        evaluation = load("system_evaluation.json")
        escalation(out, evaluation)
        batch_ranking(out, evaluation)
    if args.dataset.is_file():
        data = load_and_validate_dataset(args.dataset).drop_duplicates(keep="first").reset_index(drop=True)
        amount_by_class(out, data)
        _, _, X_test, _, _, y_test = stratified_train_validation_test_split(data, comparison["random_state"])
        pr_curves(out, comparison, X_test, y_test)
    else:
        print("  creditcard.csv not found: amount and PR-curve figures skipped")


if __name__ == "__main__":
    main()
