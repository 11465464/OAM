# plot_distance_variance.py
# -*- coding: utf-8 -*-
"""
画 BER 方差/标准差 vs 传输距离
【修改】使用 半透明95%置信区间填充带 代替误差棒
纵轴对数坐标 (Log Scale)
适配数据格式：包含 variance/std + ci_95 上下界
"""

import json
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker

ALGO_ORDER = ["ViT-only", "SC", "SCL", "BP", "SCAN"]
ALGO_LABEL = {
    "ViT-only": "ViT",
    "SC": "ViT-SC",
    "SCL": "ViT-SCL",
    "BP": "ViT-BP",
    "SCAN": "ViT-SCAN",
}

# ViT-only：黑色实线；四种译码：不同颜色虚线
LINESTYLE = {
    "ViT-only": ("-", "black"),
    "SC": ("--", "#1f77b4"),
    "SCL": ("--", "#ff7f0e"),
    "BP": ("--", "#2ca02c"),
    "SCAN": ("--", "#d62728"),
}


def load_results(json_path: Path) -> dict:
    with open(json_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    if "results_by_distance" not in data:
        raise ValueError("JSON里缺少 results_by_distance 字段")
    return data


def extract_points(data: dict, algo: str, x_min: int, x_max: int, target_key="variance"):
    """
    提取：均值 + 95%置信区间上下界
    target_key: "std" 或 "variance"
    返回：x, y_mean, y_lower, y_upper
    """
    rbd = data["results_by_distance"]
    xs, ys, ys_low, ys_high = [], [], [], []

    # 拼接置信区间key
    key_low = f"{target_key}_ci_95_lower"
    key_high = f"{target_key}_ci_95_upper"

    for dist_str, algos in rbd.items():
        try:
            d = int(dist_str)
        except ValueError:
            continue
        if d < x_min or d > x_max:
            continue
        if algo not in algos:
            continue

        val = algos[algo].get(target_key, None)
        val_low = algos[algo].get(key_low, None)
        val_high = algos[algo].get(key_high, None)

        if val is None or val_low is None or val_high is None:
            continue

        xs.append(d)
        ys.append(float(val))
        ys_low.append(float(val_low))
        ys_high.append(float(val_high))

    pairs = sorted(zip(xs, ys, ys_low, ys_high), key=lambda t: t[0])
    if not pairs:
        return np.array([]), np.array([]), np.array([]), np.array([])

    xs, ys, ys_low, ys_high = zip(*pairs)
    return (np.array(xs, dtype=float),
            np.array(ys, dtype=float),
            np.array(ys_low, dtype=float),
            np.array(ys_high, dtype=float))


def set_paper_style():
    plt.rcParams.update({
        "font.size": 11,
        "axes.labelweight": "bold",
        "axes.titleweight": "bold",
        "axes.labelsize": 12,
        "axes.titlesize": 12,
        "legend.fontsize": 10,
        "xtick.labelsize": 10,
        "ytick.labelsize": 10,
        "axes.linewidth": 1.0,
        "lines.linewidth": 2.5,
        "figure.dpi": 150,
        "savefig.dpi": 300,
        "axes.grid": True,
        "grid.linewidth": 0.7,
    })


def plot_variance_vs_distance(data: dict, out_dir: Path,
                              x_min=1000, x_max=2000,
                              y_min=1e-8, y_max=1e-1,
                              target_key="variance",
                              title=None):
    set_paper_style()
    fig, ax = plt.subplots(figsize=(6.8, 4.3))

    for algo in ALGO_ORDER:
        xs, y_mean, y_low, y_high = extract_points(
            data, algo, x_min=x_min, x_max=x_max, target_key=target_key
        )
        if len(xs) == 0:
            continue

        ls, color = LINESTYLE.get(algo, ("-", None))

        # 画均值曲线
        ax.semilogy(
            xs, y_mean,
            linestyle=ls,
            color=color,
            marker='o',
            markersize=4,
            markeredgecolor=color,
            markerfacecolor='white',
            label=ALGO_LABEL.get(algo, algo),
            zorder=2
        )

        # 画 95% 置信区间半透明填充带
        ax.fill_between(
            xs, y_low, y_high,
            color=color,
            alpha=0.4,  # 半透明
            zorder=1
        )

    ax.set_xlim(x_min, x_max)
    ax.set_ylim(y_min, y_max)

    ax.set_xlabel(
        r"Transmission Distance $Z$ (m), $C_n^2 = 1 \times 10^{-13} \, \mathrm{m}^{-2/3}$",
        fontsize=11, fontweight="bold"
    )

    if target_key == "std":
        ax.set_ylabel(r"Standard Deviation of BER ($\sigma$)")
        if title is None:
            title = r"Standard Deviation of BER vs. Transmission Distance"
    else:
        ax.set_ylabel(r"Variance of BER ($\sigma^2$)")
        if title is None:
            title = r"The Average BER Variance of Different ViT-Polar Decoding Algorithms "

    for label in ax.get_xticklabels() + ax.get_yticklabels():
        label.set_fontweight("bold")

    ax.set_title(title, fontsize=11, pad=10)
    ax.xaxis.set_major_locator(mticker.MultipleLocator(100))
    ax.xaxis.set_minor_locator(mticker.MultipleLocator(50))

    ax.yaxis.set_major_locator(mticker.LogLocator(base=10, numticks=10))
    ax.yaxis.set_minor_locator(mticker.LogLocator(base=10, subs="auto", numticks=100))
    ax.yaxis.set_minor_formatter(mticker.NullFormatter())

    ax.grid(True, which="major", linestyle="-", alpha=0.35)
    ax.grid(True, which="minor", linestyle=":", alpha=0.25)

    ax.legend(frameon=True, fancybox=True, framealpha=0.9, borderpad=0.6, loc="lower right")
    fig.tight_layout()

    out_dir.mkdir(parents=True, exist_ok=True)
    suffix = "std" if target_key == "std" else "variance"
    png_path = out_dir / f"ber_{suffix}_vs_distance.png"
    pdf_path = out_dir / f"ber_{suffix}_vs_distance.pdf"

    fig.savefig(png_path, bbox_inches="tight")
    fig.savefig(pdf_path, bbox_inches="tight")
    plt.close(fig)

    return png_path, pdf_path


def main():
    # ================== 【关键配置】 ==================
    json_path = Path("variance_results/ber_variance_N32_K16_runs2000_20260409_215705.json")
    out_dir = Path("figures")
    x_min, x_max = 1000, 2000
    target_key = "variance"  # 可选 "std"
    y_min, y_max = 1e-6, 1e-1
    # ==================================================

    if not json_path.exists():
        raise FileNotFoundError(f"找不到JSON文件: {json_path.resolve()}")

    print(f"正在绘制: {'方差 (Variance)' if target_key == 'variance' else '标准差 (Std)'}\n"
          f"样式: 均值曲线 + 半透明95%置信区间填充带")

    data = load_results(json_path)
    png_path, pdf_path = plot_variance_vs_distance(
        data, out_dir, x_min, x_max, y_min, y_max, target_key
    )

    print(f"✅ 图片已生成:\n   PNG: {png_path}\n   PDF: {pdf_path}")


if __name__ == "__main__":
    main()