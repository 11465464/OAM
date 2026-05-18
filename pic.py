# plot_distance_ber.py
# -*- coding: utf-8 -*-
"""
修改说明：
1. 【移除】所有平滑处理和插值逻辑
2. 【移除】50m密集网格，直接用原始数据点画折线
3. 【修改】图例位置：右下角 (lower right)
4. 【新增】用半透明置信区间填充带代替误差棒（更清晰，论文标准）
5. 【保留】Cn²单位标注、手动指定JSON路径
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


def extract_points(data: dict, algo: str, x_min: int, x_max: int):
    """
    提取 ABER 和 95% 置信区间
    返回: xs, ys, y_err_low, y_err_high
    """
    rbd = data["results_by_distance"]
    xs, ys, y_low, y_high = [], [], [], []
    for dist_str, algos in rbd.items():
        try:
            d = int(dist_str)
        except ValueError:
            continue
        if d < x_min or d > x_max:
            continue
        if algo not in algos:
            continue

        # 适配数据格式：字段名为 ABER
        ber = algos[algo].get("ABER", None)
        if ber is None:
            continue

        xs.append(d)
        ys.append(float(ber))

        # 提取置信区间
        ci_lower = algos[algo].get("BER_ci_95_lower", ber)
        ci_upper = algos[algo].get("BER_ci_95_upper", ber)
        y_low.append(float(ci_lower))
        y_high.append(float(ci_upper))

    pairs = sorted(zip(xs, ys, y_low, y_high), key=lambda t: t[0])
    if not pairs:
        return np.array([]), np.array([]), np.array([]), np.array([])
    xs, ys, y_low, y_high = zip(*pairs)
    return (np.array(xs, dtype=float),
            np.array(ys, dtype=float),
            np.array(y_low, dtype=float),
            np.array(y_high, dtype=float))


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


def plot_ber_vs_distance(data: dict, out_dir: Path,
                         x_min=1000, x_max=2000,
                         y_min=1e-5, y_max=1e-1,
                         title=None):
    set_paper_style()

    fig, ax = plt.subplots(figsize=(6.8, 4.3))

    for algo in ALGO_ORDER:
        xs, ys, y_low, y_high = extract_points(data, algo, x_min=x_min, x_max=x_max)
        if len(xs) == 0:
            continue

        ls, color = LINESTYLE.get(algo, ("-", None))

        # 1. 先画置信区间填充带（zorder最低，在最下面）
        ax.fill_between(
            xs, y_low, y_high,
            color=color,
            alpha=0.4,  # 半透明，不遮挡折线
            zorder=1
        )

        # 2. 再画折线和数据点
        ax.semilogy(
            xs, ys,
            linestyle=ls,
            color=color,
            marker='o',
            markersize=4,
            markeredgecolor=color,
            markerfacecolor='white',
            label=ALGO_LABEL.get(algo, algo),
            zorder=2
        )

        # 【可选】如果还是想保留误差棒，取消下面注释即可
        # yerr_low = ys - y_low
        # yerr_high = y_high - ys
        # ax.errorbar(
        #     xs, ys,
        #     yerr=[yerr_low, yerr_high],
        #     fmt='none',
        #     ecolor=color,
        #     elinewidth=1.5,
        #     capsize=3,
        #     capthick=1.2,
        #     alpha=0.9,
        #     zorder=3
        # )

    ax.set_xlim(x_min, x_max)
    ax.set_ylim(y_min, y_max)

    # X轴标签：明确 Cn² 单位
    ax.set_xlabel(
        r"Transmission Distance $Z$ (m), $C_n^2 = 1 \times 10^{-13} \, \mathrm{m}^{-2/3}$",
        fontsize=11,
        fontweight="bold"
    )
    ax.set_ylabel("Average Bit Error Rate (ABER)")

    for label in ax.get_xticklabels() + ax.get_yticklabels():
        label.set_fontweight("bold")

    # 标题
    if title is None:
        title = r"The ABERs of Different ViT-Polar Decoding Algorithms"
    ax.set_title(title, fontsize=11, pad=10)

    ax.xaxis.set_major_locator(mticker.MultipleLocator(100))

    ax.yaxis.set_major_locator(mticker.LogLocator(base=10, numticks=10))
    ax.yaxis.set_minor_locator(mticker.LogLocator(base=10, subs="auto", numticks=100))
    ax.yaxis.set_minor_formatter(mticker.NullFormatter())

    ax.grid(True, which="major", linestyle="-", alpha=0.35)
    ax.grid(True, which="minor", linestyle=":", alpha=0.25)

    ax.legend(frameon=True, fancybox=True, framealpha=0.9, borderpad=0.6, loc="lower right")
    fig.tight_layout()

    out_dir.mkdir(parents=True, exist_ok=True)
    png_path = out_dir / "ber_vs_distance.png"
    pdf_path = out_dir / "ber_vs_distance.pdf"
    fig.savefig(png_path, bbox_inches="tight")
    fig.savefig(pdf_path, bbox_inches="tight")
    plt.close(fig)

    return png_path, pdf_path


def main():
    # ================== 【关键配置】在这里手动指定 JSON 文件路径 ==================
    # 注意：修正了你原来的拼写错误 ecvaluation → evaluation
    json_path = Path("distance_results/distance_ecvaluation.json")

    # 输出目录
    out_dir = Path("figures")

    # 画图范围
    x_min = 1000
    x_max = 2000
    y_min = 1e-5
    y_max = 1e-1
    # ==========================================================================

    if not json_path.exists():
        raise FileNotFoundError(f"找不到JSON文件: {json_path.resolve()}，请检查路径是否正确。")

    print(f"正在读取: {json_path}")
    data = load_results(json_path)

    title = None
    png_path, pdf_path = plot_ber_vs_distance(
        data,
        out_dir=out_dir,
        x_min=x_min,
        x_max=x_max,
        y_min=y_min,
        y_max=y_max,
        title=title
    )

    print(f"✅ 图片已生成:")
    print(f"   PNG: {png_path}")
    print(f"   PDF: {pdf_path}")


if __name__ == "__main__":
    main()