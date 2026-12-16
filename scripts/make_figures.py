"""Generate the figures used in the report."""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
from sklearn.metrics import precision_recall_curve

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.data import load_secom


RESULTS = PROJECT_ROOT / "results"
FIGURES = RESULTS / "figures"
FIGURES.mkdir(parents=True, exist_ok=True)

plt.rcParams.update(
    {
        "font.sans-serif": ["Microsoft YaHei", "SimHei", "Noto Sans SC"],
        "axes.unicode_minus": False,
        "font.size": 8,
        "axes.titlesize": 9,
        "axes.labelsize": 8,
        "xtick.labelsize": 7,
        "ytick.labelsize": 7,
        "legend.fontsize": 7,
        "figure.dpi": 120,
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.03,
    }
)

MODEL_ORDER = ["LR", "RF", "XGBoost", "MLP", "1D-CNN"]
COLORS = {
    "LR": "#4C72B0",
    "RF": "#DD8452",
    "XGBoost": "#55A868",
    "MLP": "#8172B3",
    "1D-CNN": "#C44E52",
}


def pipeline_figure() -> None:
    fig, ax = plt.subplots(figsize=(6.7, 1.75))
    ax.set_xlim(0, 6.7)
    ax.set_ylim(0, 1.75)
    ax.axis("off")
    boxes = [
        ("SECOM 数据", "1567 片 × 590 传感器\n104 个失效（6.64%）"),
        ("折内预处理", "中位数插补 + 缺失指示\nRobust 标准化 · F 检验 Top-k"),
        ("模型比较", "LR · RF · XGBoost\nMLP · 1D-CNN"),
        ("评估与分析", "5×5 重复分层 CV\n时间外推 · SHAP · 阈值"),
    ]
    width, gap, y0, height = 1.53, 0.18, 0.62, 0.92
    x_positions = []
    for i, (title, subtitle) in enumerate(boxes):
        x = 0.03 + i * (width + gap)
        x_positions.append(x)
        patch = FancyBboxPatch(
            (x, y0),
            width,
            height,
            boxstyle="round,pad=0.02,rounding_size=0.08",
            linewidth=0.8,
            edgecolor="#4C5B70",
            facecolor="#F5F7FA",
        )
        ax.add_patch(patch)
        ax.text(
            x + width / 2,
            y0 + height * 0.66,
            title,
            ha="center",
            va="center",
            fontsize=7.6,
            fontweight="bold",
            color="#1F2937",
        )
        ax.text(
            x + width / 2,
            y0 + height * 0.30,
            subtitle,
            ha="center",
            va="center",
            fontsize=6.3,
            color="#374151",
            linespacing=1.25,
        )
    for i in range(len(boxes) - 1):
        start = x_positions[i] + width + 0.015
        end = x_positions[i + 1] - 0.015
        ax.add_patch(
            FancyArrowPatch(
                (start, y0 + height / 2),
                (end, y0 + height / 2),
                arrowstyle="-|>",
                mutation_scale=8,
                linewidth=0.9,
                color="#4C5B70",
            )
        )
    ax.text(
        0.03,
        0.25,
        "防泄漏约束：插补、标准化、特征选择只在训练折内拟合；外层每折独立重新训练。",
        ha="left",
        va="center",
        fontsize=6.6,
        color="#6B7280",
    )
    fig.savefig(FIGURES / "fig1_pipeline.png")
    plt.close(fig)


def data_overview() -> None:
    _, y, timestamps = load_secom()
    fig, axes = plt.subplots(1, 2, figsize=(6.7, 2.35))

    ax = axes[0]
    counts = [int((y == 0).sum()), int((y == 1).sum())]
    bars = ax.bar(
        ["正常", "失效"],
        counts,
        color=["#8EA9C1", "#C44E52"],
        width=0.55,
        edgecolor="white",
    )
    ax.set_yscale("log")
    ax.set_ylim(40, 3000)
    ax.set_ylabel("晶圆数（对数坐标）")
    ax.set_title("(a) 类别分布")
    for bar, count, rate in zip(bars, counts, [counts[0] / len(y), counts[1] / len(y)]):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            count * 1.18,
            f"{count}\n({rate:.1%})",
            ha="center",
            va="bottom",
            fontsize=7,
        )
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    ax = axes[1]
    frame = pd.DataFrame({"y": y, "time": timestamps})
    weekly = frame.set_index("time").resample("W").y.agg(["size", "sum"])
    weekly["rate"] = weekly["sum"] / weekly["size"] * 100
    ax.bar(
        weekly.index,
        weekly["size"],
        width=4.5,
        color="#D7DEE8",
        label="晶圆数",
    )
    ax.set_ylabel("每周晶圆数")
    ax.set_title("(b) 按周统计的失效比例")
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%m-%d"))
    ax.xaxis.set_major_locator(mdates.WeekdayLocator(interval=2))
    ax.tick_params(axis="x", rotation=35)
    ax2 = ax.twinx()
    ax2.plot(
        weekly.index,
        weekly["rate"],
        color="#C44E52",
        marker="o",
        markersize=2.5,
        linewidth=1.0,
        label="失效率",
    )
    ax2.set_ylabel("失效率（%）")
    ax2.set_ylim(0, max(weekly["rate"].max() * 1.35, 10))
    lines = ax.get_legend_handles_labels()[0] + ax2.get_legend_handles_labels()[0]
    labels = ax.get_legend_handles_labels()[1] + ax2.get_legend_handles_labels()[1]
    ax.legend(lines, labels, loc="upper right", frameon=False)
    ax.spines["top"].set_visible(False)
    fig.tight_layout()
    fig.savefig(FIGURES / "fig2_data_overview.png")
    plt.close(fig)


def model_comparison() -> None:
    predictions = pd.read_csv(RESULTS / "cv_predictions.csv")
    fold_metrics = pd.read_csv(RESULTS / "cv_fold_metrics.csv")
    _, y, _ = load_secom()
    n = len(y)
    recall_grid = np.linspace(0, 1, 101)

    fig, axes = plt.subplots(
        1, 2, figsize=(6.7, 2.55), gridspec_kw={"width_ratios": [1.1, 1.0]}
    )
    ax = axes[0]
    for model in MODEL_ORDER:
        model_preds = predictions[predictions["model"] == model]
        curves = []
        for repeat, group in model_preds.groupby("repeat"):
            oof = np.full(n, np.nan)
            oof[group["sample_index"].to_numpy()] = group["y_prob"].to_numpy()
            if np.isnan(oof).any():
                continue
            precision, recall, _ = precision_recall_curve(y, oof)
            # sklearn returns recall in decreasing order; interpolate on an
            # increasing recall grid.
            curves.append(np.interp(recall_grid, recall[::-1], precision[::-1]))
        mean_curve = np.mean(curves, axis=0)
        ax.plot(
            recall_grid,
            mean_curve,
            label=model,
            linewidth=1.25,
            color=COLORS[model],
        )
    ax.axhline(y.mean(), color="#888888", linestyle="--", linewidth=0.8, label="随机基线")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.0)
    ax.set_xlabel("召回率 Recall")
    ax.set_ylabel("精确率 Precision")
    ax.set_title("(a) 平均 PR 曲线（5 次重复的 OOF 预测）")
    ax.legend(frameon=False, loc="upper right")
    ax.grid(alpha=0.2, linewidth=0.5)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    ax = axes[1]
    stats = (
        fold_metrics.groupby("model")["ap"]
        .agg(["mean", "std"])
        .reindex(MODEL_ORDER)
    )
    x = np.arange(len(MODEL_ORDER))
    ax.bar(
        x,
        stats["mean"],
        yerr=stats["std"],
        capsize=2.5,
        color=[COLORS[m] for m in MODEL_ORDER],
        alpha=0.88,
        width=0.62,
    )
    ax.axhline(y.mean(), color="#888888", linestyle="--", linewidth=0.8)
    for i, (mean, std) in enumerate(zip(stats["mean"], stats["std"])):
        ax.text(i, mean + std + 0.012, f"{mean:.3f}", ha="center", va="bottom", fontsize=6.8)
    ax.set_xticks(x)
    ax.set_xticklabels(MODEL_ORDER, rotation=20)
    ax.set_ylabel("平均精度 AP")
    ax.set_title("(b) AP 均值与标准差（25 折）")
    ax.set_ylim(0, max(stats["mean"] + stats["std"]) * 1.25)
    ax.grid(axis="y", alpha=0.2, linewidth=0.5)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.tight_layout()
    fig.savefig(FIGURES / "fig3_model_comparison.png")
    plt.close(fig)


def interpretation() -> None:
    shap_data = np.load(RESULTS / "shap_analysis.npz", allow_pickle=True)
    shap_importance = pd.DataFrame(
        {
            "feature": shap_data["feature_names"].astype(str),
            "mean_abs_shap": np.abs(shap_data["shap_values"]).mean(axis=0),
            "mean_shap": shap_data["shap_values"].mean(axis=0),
        }
    ).sort_values("mean_abs_shap", ascending=False)
    cv_summary = pd.read_csv(RESULTS / "cv_summary.csv")
    temporal = pd.read_csv(RESULTS / "temporal_metrics.csv")

    fig, axes = plt.subplots(
        1, 2, figsize=(6.7, 2.65), gridspec_kw={"width_ratios": [1.0, 1.1]}
    )
    ax = axes[0]
    top = shap_importance.head(15).iloc[::-1]
    ax.barh(top["feature"], top["mean_abs_shap"], color="#4C72B0", height=0.72)
    ax.set_xlabel("平均 |SHAP|（对数几率）")
    ax.set_title("(a) 随机森林 Top-15 特征归因")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.tick_params(axis="y", labelsize=6.3)

    ax = axes[1]
    order = MODEL_ORDER
    cv_map = cv_summary.set_index("model")["ap_mean"].reindex(order)
    temporal_map = temporal.set_index("model")["ap"].reindex(order)
    x = np.arange(len(order))
    width = 0.36
    ax.bar(
        x - width / 2,
        cv_map,
        width,
        label="5×5 随机 CV",
        color="#4C72B0",
    )
    ax.bar(
        x + width / 2,
        temporal_map,
        width,
        label="时间外推",
        color="#DD8452",
    )
    for i, (cv_value, temporal_value) in enumerate(zip(cv_map, temporal_map)):
        ax.text(i - width / 2, cv_value + 0.005, f"{cv_value:.2f}", ha="center", fontsize=6.3)
        ax.text(
            i + width / 2,
            temporal_value + 0.005,
            f"{temporal_value:.2f}",
            ha="center",
            fontsize=6.3,
        )
    ax.set_xticks(x)
    ax.set_xticklabels(order, rotation=20)
    ax.set_ylabel("平均精度 AP")
    ax.set_title("(b) 随机 CV 与时间外推的 AP 对比")
    ax.set_ylim(0, max(cv_map.max(), temporal_map.max()) * 1.3)
    ax.legend(frameon=False, loc="upper right")
    ax.grid(axis="y", alpha=0.2, linewidth=0.5)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.tight_layout()
    fig.savefig(FIGURES / "fig4_interpretation.png")
    plt.close(fig)


def main():
    pipeline_figure()
    data_overview()
    model_comparison()
    interpretation()
    print("Figures written to", FIGURES)


if __name__ == "__main__":
    main()
