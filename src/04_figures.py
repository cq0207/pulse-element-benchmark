# -*- coding: utf-8 -*-
"""投稿版图件生成（Chinese Medicine / Springer 标准）
规范: 英文 · 300dpi · 单独文件 PNG+TIFF · 面板(A)(B)标注 · 色盲友好调色板 · Arial
"""
import os, sys, json
import numpy as np, pandas as pd
from scipy.signal import savgol_filter
from scipy.integrate import simpson
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch

# ── 期刊级全局样式 ──
plt.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9,
    "axes.linewidth": 0.8, "xtick.major.width": 0.8, "ytick.major.width": 0.8,
    "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 8,
    "figure.dpi": 300, "savefig.dpi": 300, "savefig.bbox": "tight",
})
BLUE, VERM, GREEN, PINK, ORANGE, SKY, BLACK = ("#0072B2", "#D55E00", "#009E73",
                                               "#CC79A7", "#E69F00", "#56B4E9", "#111111")
BASE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(BASE, "..", "figures")
os.makedirs(OUT, exist_ok=True)
PART1 = os.environ.get("PULSE_DATA_ROOT", os.path.join(BASE, "..", "data"))

def panel_label(ax, s):
    ax.text(-0.14, 1.06, s, transform=ax.transAxes, fontsize=13, fontweight="bold",
            fontfamily="Arial", va="top")

def save(fig, name):
    fig.savefig(os.path.join(OUT, f"{name}.png"))
    fig.savefig(os.path.join(OUT, f"{name}.tiff"), pil_kwargs={"compression": "tiff_lzw"})
    plt.close(fig)
    print(f"saved {name}.png/.tiff")

g = pd.read_csv(os.path.join(BASE, "输出", "扩样_受试者参数_472.csv"))

# ════════ Fig 1: 特征点示意 + 要素映射 ════════
rel = json.load(open(os.path.join(PART1, "28239251", "Figshare",
                                  "Post-Processing_DataSet.json"), encoding="utf-8"))
fig, axes = plt.subplots(1, 2, figsize=(7.08, 2.9), gridspec_kw={"width_ratios": [1.35, 1]})
ax = axes[0]
for k in range(4):
    sig = np.asarray(rel[k]["signal_Normalized"], float) + 1.9 * (3 - k)
    ax.plot(sig, lw=1.1, color=[BLUE, GREEN, ORANGE, VERM][k])
    fp = [min(int(round(p)), len(sig) - 1) for p in rel[k]["feature_points"]]
    ax.plot(fp, sig[fp], "o", ms=4, color="k", zorder=5, mfc="w", mew=0.9)
pts_lab = ["S", "P1", "T", "D", "W"]
s0 = np.asarray(rel[0]["signal_Normalized"], float) + 1.9 * 3
fp0 = [min(int(round(p)), len(s0) - 1) for p in rel[0]["feature_points"]]
for p, lb in zip(fp0, pts_lab):
    ax.annotate(lb, (p, s0[p]), xytext=(3, 5), textcoords="offset points",
                fontsize=9, fontweight="bold")
ax.set_xlabel("Samples within one pulse cycle")
ax.set_ylabel("Normalized amplitude (offset per subject)")
ax.spines[["top", "right"]].set_visible(False)
panel_label(ax, "(A)")

ax = axes[1]
ax.axis("off")
rows = [
    ("Element (TCM)", "Parameter", "Pulse concept"),
    ("Xing-tension", "h2/h1, h3/h1", "Wiry (xian)"),
    ("Xing-smoothness", "h5/h1, dicrotic amp.", "Slippery (hua)"),
    ("Xing-width", "w/t", "Full / thin (hong/xi)"),
    ("Shu-rate", "HR (anchored)", "Slow / rapid (chi/shuo)"),
    ("Shi-force", "t1/t, upstroke slope", "Excess / deficient (shi/xu)"),
]
y0 = 0.95
for i, (a, b, c) in enumerate(rows):
    w = "bold" if i == 0 else "normal"
    fc = "#eef2f7" if i == 0 else ("white" if i % 2 else "#f8f9fa")
    ax.add_patch(plt.Rectangle((-0.02, y0 - 0.145), 1.04, 0.15, transform=ax.transAxes,
                               fc=fc, ec="#cbd5e1", lw=0.5))
    ax.text(0.02, y0 - 0.07, a, transform=ax.transAxes, fontsize=8, fontweight=w, va="center")
    ax.text(0.44, y0 - 0.07, b, transform=ax.transAxes, fontsize=8, fontweight=w, va="center")
    ax.text(0.76, y0 - 0.07, c, transform=ax.transAxes, fontsize=8, fontweight=w, va="center")
    y0 -= 0.16
ax.set_xlim(0, 1); ax.set_ylim(0, 1)
panel_label(ax, "(B)")
fig.tight_layout(w_pad=2.5)
save(fig, "Fig1_StudyDesign")

# ════════ Fig 2: 要素-年龄轨迹 (471人) ════════
fig, axes = plt.subplots(1, 4, figsize=(7.08, 1.95))
panels = [
    ("h3_h1", "Tidal-wave ratio h3/h1", BLUE, "Tension (wiry)"),
    ("h5_h1", "Dicrotic-wave ratio h5/h1", VERM, "Smoothness (slippery)"),
    ("dicrotic_amp", "Dicrotic amplitude (h5−h4)", GREEN, "Smoothness"),
]
xs_line = np.linspace(g.age.min(), g.age.max(), 50)
for ax, (p, lab, c, sub) in zip(axes[:3], panels):
    ax.scatter(g.age, g[p], s=5, alpha=0.30, c=c, lw=0)
    z = np.polyfit(g.age, g[p], 1)
    ax.plot(xs_line, np.polyval(z, xs_line), color=BLACK, lw=1.4, ls="--")
    r = g.age.corr(g[p])
    ax.set_xlabel("Age (years)")
    ax.set_title(f"{lab}\n{sub}, r = {r:+.2f}", fontsize=8)
    ax.spines[["top", "right"]].set_visible(False)
axes[0].set_ylabel("Parameter value")
for ax, s in zip(axes, "ABCD"):
    panel_label(ax, f"({s})")
ax = axes[3]
bins = pd.cut(g.age, [15, 30, 40, 50, 60, 90],
              labels=["16-30", "31-40", "41-50", "51-60", "61+"])
med = g.groupby(bins, observed=True)[["h3_h1", "h5_h1"]].median()
ax.plot(med.index.astype(str), med.h3_h1, "o-", color=BLUE, lw=1.4, ms=4, label="h3/h1")
ax2 = ax.twinx()
ax2.plot(med.index.astype(str), med.h5_h1, "s--", color=VERM, lw=1.4, ms=4, label="h5/h1")
ax.set_ylabel("h3/h1 (median)", color=BLUE)
ax2.set_ylabel("h5/h1 (median)", color=VERM)
ax.tick_params(axis="x", rotation=45)
ax.set_xlabel("Age group")
ax.set_title("Age-group medians", fontsize=8)
ax.spines[["top"]].set_visible(False); ax2.spines[["top"]].set_visible(False)
fig.tight_layout(w_pad=2.2)
save(fig, "Fig2_ElementTrajectories")

# ════════ Fig 3: 基线对比 + 预测散点 ════════
# 复算 RF 预测（与报告口径一致：周期级、女性、要素特征）
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score
cyc = pd.read_csv(os.path.join(BASE, "输出", "扩样_全周期参数.csv"))
FEATS = ["h2_h1", "h3_h1", "h4_h1", "h5_h1", "dicrotic_amp", "w_t", "t1_t", "t4_t", "DBP", "SBP"]
d = cyc[cyc.Sex == "Female"]
Xtr, Xte, ytr, yte = train_test_split(d[FEATS].values, d.age.values, test_size=0.3, random_state=42)
rf = RandomForestRegressor(n_estimators=100, max_depth=25, random_state=42).fit(Xtr, ytr)
pred = rf.predict(Xte)
fig, axes = plt.subplots(1, 2, figsize=(7.08, 3.0), gridspec_kw={"width_ratios": [1.1, 1]})
ax = axes[0]
sets = ["Engineering\nfeatures\n(n=15)", "Element\nparameters\n(n=8)", "Fusion\n(n=23)"]
male_rmse, fem_rmse = [8.57, 9.37, 7.02], [8.76, 6.79, 8.29]
x = np.arange(3); w = 0.36
ax.bar(x - w/2, male_rmse, w, color=BLUE, label="Male", lw=0)
ax.bar(x + w/2, fem_rmse, w, color=VERM, label="Female", lw=0)
for xi, v in zip(x - w/2, male_rmse):
    ax.text(xi, v + 0.12, f"{v:.2f}", ha="center", fontsize=7.5)
for xi, v in zip(x + w/2, fem_rmse):
    ax.text(xi, v + 0.12, f"{v:.2f}", ha="center", fontsize=7.5)
ax.set_xticks(x); ax.set_xticklabels(sets)
ax.set_ylabel("RF RMSE (years)")
ax.set_ylim(0, 10.8)
ax.legend(frameon=False, loc="upper right")
ax.spines[["top", "right"]].set_visible(False)
ax.set_title("Vascular-age estimation by feature set", fontsize=8.5)
panel_label(ax, "(A)")
ax = axes[1]
ax.scatter(yte, pred, s=8, alpha=0.45, c=VERM, lw=0)
lims = [yte.min() - 2, yte.max() + 2]
ax.plot(lims, lims, "k--", lw=0.9)
ax.set_xlim(lims); ax.set_ylim(lims)
rmse = np.sqrt(mean_squared_error(yte, pred)); r2 = r2_score(yte, pred)
ax.set_xlabel("Chronological age (years)")
ax.set_ylabel("Predicted age (years)")
ax.set_title(f"Element parameters, RF, female\nRMSE = {rmse:.2f} y, R$^2$ = {r2:.2f}", fontsize=8.5)
ax.spines[["top", "right"]].set_visible(False)
panel_label(ax, "(B)")
fig.tight_layout(w_pad=2.2)
save(fig, "Fig3_Benchmark")

# ════════ Fig 4: 泄漏效应 ════════
fig, axes = plt.subplots(1, 2, figsize=(7.08, 2.8))
ax = axes[0]
modes = ["Cycle-level split\n(original protocol)", "Subject-level split\n(honest)"]
male_r2, fem_r2 = [0.63, 0.03], [0.60, 0.18]
x = np.arange(2); w = 0.36
ax.bar(x - w/2, male_r2, w, color=BLUE, label="Male", lw=0)
ax.bar(x + w/2, fem_r2, w, color=VERM, label="Female", lw=0)
for xi, v in zip(x - w/2, male_r2):
    ax.text(xi, v + 0.015, f"{v:.2f}", ha="center", fontsize=8)
for xi, v in zip(x + w/2, fem_r2):
    ax.text(xi, v + 0.015, f"{v:.2f}", ha="center", fontsize=8)
ax.set_xticks(x); ax.set_xticklabels(modes, fontsize=8)
ax.set_ylabel("R$^2$ (RF, element parameters)")
ax.set_ylim(0, 0.75)
ax.legend(frameon=False)
ax.spines[["top", "right"]].set_visible(False)
ax.set_title("Subject leakage inflates apparent performance", fontsize=8.5)
panel_label(ax, "(A)")
ax = axes[1]
male_rmse2, fem_rmse2 = [9.37, 14.08], [6.79, 11.71]
ax.bar(x - w/2, male_rmse2, w, color=BLUE, label="Male", lw=0)
ax.bar(x + w/2, fem_rmse2, w, color=VERM, label="Female", lw=0)
for xi, v in zip(x - w/2, male_rmse2):
    ax.text(xi, v + 0.2, f"{v:.1f}", ha="center", fontsize=8)
for xi, v in zip(x + w/2, fem_rmse2):
    ax.text(xi, v + 0.2, f"{v:.1f}", ha="center", fontsize=8)
ax.set_xticks(x); ax.set_xticklabels(modes, fontsize=8)
ax.set_ylabel("RMSE (years)")
ax.set_ylim(0, 16.5)
ax.spines[["top", "right"]].set_visible(False)
ax.set_title("Corresponding error inflation", fontsize=8.5)
panel_label(ax, "(B)")
fig.tight_layout(w_pad=2.2)
save(fig, "Fig4_Leakage")

print("\n全部投稿图件完成 →", OUT)
