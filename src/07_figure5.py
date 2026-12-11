# -*- coding: utf-8 -*-
"""Fig5 独立渲染（读取已存结果，快速迭代样式）"""
import os, sys
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "font.size": 9, "axes.labelsize": 9, "xtick.labelsize": 8, "ytick.labelsize": 8,
    "axes.linewidth": 0.8, "figure.dpi": 300, "savefig.dpi": 300,
})
BLUE, VERM, GREEN, SKY = "#0072B2", "#D55E00", "#009E73", "#56B4E9"
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
BASE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(BASE, "输出")
FIGDIR = os.path.join(BASE, "投稿包", "figures")

stab = pd.read_csv(os.path.join(OUT, "组套索_要素入选频率.csv"))
EN = {"Tension 形·紧张度": "Tension (xing)", "Smoothness 形·流利度": "Smoothness (xing)",
      "Width 形·宽度": "Width (xing)", "Rate 数": "Rate (shu)", "Force 势": "Force (shi)",
      "Clinical 临床对照": "Clinical (BP)"}
stab["element"] = stab["element"].map(lambda s: EN.get(s, s))
comp = pd.read_csv(os.path.join(OUT, "组套索_模型对比.csv"), index_col=0)
perm = np.load(os.path.join(OUT, "组套索_置换分布.npy"))
real = 11.493
pval = float((perm <= real).mean())

def plabel(ax, s, x=0.97, y=0.96):
    """无边框面板字母：默认右上角，(A) 单独放灰色条右侧空白区"""
    ax.text(x, y, s, transform=ax.transAxes, fontsize=13, fontweight="bold",
            fontfamily="Arial", va="top", ha="right", zorder=100)

fig, axes = plt.subplots(1, 3, figsize=(7.08, 2.7))
cols = [VERM, GREEN, "#E69F00", SKY, "#CC79A7", "#6b7280"]
ax = axes[0]
ax.barh(stab.element.values[::-1], stab.freq_sparse.values[::-1],
        color=cols[::-1][:len(stab)][::-1], height=0.62)
ax.set_xlabel("Selection frequency (200 subsamples)")
ax.set_xlim(0, 1.05)
ax.tick_params(axis="y", labelsize=7.5)
ax.set_title("Stability selection (sparse λ)", fontsize=8.5)
ax.spines[["top", "right"]].set_visible(False)
# (A) 左移至 y 轴标签列正上方（Tension (xing) 等标签所在列的顶端）
ax.text(-0.34, 1.03, "(A)", transform=ax.transAxes, fontsize=13, fontweight="bold",
        fontfamily="Arial", va="bottom", ha="left")

ax = axes[1]
en = ["OLS", "LASSO", "Group\nLasso", "Random\nForest"]
vals = comp.RMSE.values
ax.bar(np.arange(len(vals)), vals, color=[BLUE, SKY, VERM, GREEN], width=0.62)
for i, v in enumerate(vals):
    ax.text(i, v + 0.07, f"{v:.2f}", ha="center", fontsize=7.5)
ax.set_xticks(np.arange(len(vals)))
ax.set_xticklabels(en, fontsize=7.5)
ax.set_ylabel("CV RMSE (years)")
ax.set_ylim(0, vals.max() * 1.28)
ax.set_title("Subject-level CV, all models", fontsize=8.5)
ax.spines[["top", "right"]].set_visible(False)
plabel(ax, "(B)")

ax = axes[2]
ax.hist(perm, bins=25, color="#cbd5e1", edgecolor="white")
ax.axvline(real, color=VERM, lw=1.8, zorder=10)
ax.text(0.97, 0.52, f"TCM grouping\nRMSE {real:.2f} y", transform=ax.transAxes,
        color=VERM, fontsize=7.5, ha="right")
ax.set_xlabel("CV RMSE of random groupings")
ax.set_ylabel("Count")
ax.set_title(f"Permutation test (p = {pval:.3f})", fontsize=8.5)
ax.spines[["top", "right"]].set_visible(False)
plabel(ax, "(C)")

fig.tight_layout(w_pad=2.2)
fig.savefig(os.path.join(FIGDIR, "Fig5_GroupModel.png"), bbox_inches="tight")
fig.savefig(os.path.join(FIGDIR, "Fig5_GroupModel.tiff"), bbox_inches="tight",
            pil_kwargs={"compression": "tiff_lzw"})
plt.close(fig)
print("Fig5 已独立渲染完成")
