# -*- coding: utf-8 -*-
"""方案①修正版：稀疏λ下的稳定性选择 + 分组置换检验（有功效版本）"""
import os, sys
import numpy as np, pandas as pd
from sklearn.model_selection import KFold
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "font.size": 9, "axes.labelsize": 9, "xtick.labelsize": 8, "ytick.labelsize": 8,
    "axes.linewidth": 0.8, "figure.dpi": 300, "savefig.dpi": 300, "savefig.bbox": "tight",
})
BLUE, VERM, GREEN, PINK, ORANGE, SKY = "#0072B2", "#D55E00", "#009E73", "#CC79A7", "#E69F00", "#56B4E9"
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
BASE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(BASE, "输出")
FIGDIR = os.path.join(BASE, "投稿包", "figures")

g = pd.read_csv(os.path.join(OUT, "扩样_受试者参数_472.csv"))
GROUPS = {
    "Tension 形·紧张度": ["h2_h1", "h3_h1"],
    "Smoothness 形·流利度": ["h5_h1", "dicrotic_amp", "h4_h1"],
    "Width 形·宽度": ["w_t"],
    "Rate 数": ["HR_rel"],
    "Force 势": ["t1_t"],
    "Clinical 临床对照": ["SBP", "DBP"],
}
FEATS = [f for fs in GROUPS.values() for f in fs]
g_idx = np.concatenate([[gi] * len(fs) for gi, fs in enumerate(GROUPS.values())]).astype(int)
g_size = np.array([len(fs) for fs in GROUPS.values()], float)
GNAMES = list(GROUPS.keys())
X = g[FEATS].values.astype(float)
y = g["age"].values.astype(float)
n, p = X.shape

def gl_fit(Xs, yc, groups, sizes, lam, n_iter=800, tol=1e-8):
    L = np.linalg.norm(Xs, 2) ** 2 / len(yc)
    t = 1.0
    w = np.zeros(Xs.shape[1]); v = w.copy()
    key = lam * np.sqrt(sizes)
    for _ in range(n_iter):
        grad = Xs.T @ (Xs @ v - yc) / len(yc)
        z = v - grad / L
        w_new = np.zeros_like(w)
        for gi in range(len(sizes)):
            m = groups == gi
            wg = z[m]; nr = np.linalg.norm(wg)
            if nr > key[gi]:
                w_new[m] = (1 - key[gi] / nr) * wg
        t_new = (1 + np.sqrt(1 + 4 * t * t)) / 2
        v = w_new + ((t - 1) / t_new) * (w_new - w)
        if np.max(np.abs(w_new - w)) < tol:
            return w_new
        w, t = w_new, t_new
    return w

def cv_eval(groups, lam, k=5, seed=0):
    kf = KFold(n_splits=k, shuffle=True, random_state=seed)
    pred = np.zeros_like(y)
    for tr, te in kf.split(X):
        mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-9
        w = gl_fit((X[tr] - mu) / sd, y[tr] - y[tr].mean(), groups, g_size, lam)
        pred[te] = (X[te] - mu) / sd @ w + y[tr].mean()
    rmse = float(np.sqrt(np.mean((y - pred) ** 2)))
    # 全量拟合的入选组（代表性选择）
    mu, sd = X.mean(0), X.std(0) + 1e-9
    w_full = gl_fit((X - mu) / sd, y - y.mean(), groups, g_size, lam)
    sel = {GNAMES[gi] for gi in range(len(g_size)) if np.linalg.norm(w_full[g_idx == gi]) > 1e-8}
    return rmse, sel

# ── 选 λ_sparse：全量拟合恰好入选 3 组的 λ ──
mu0, sd0 = X.mean(0), X.std(0) + 1e-9
Xz = (X - mu0) / sd0
# λ 上界：任一组进入前的最大 λ
gr = Xz.T @ (y - y.mean()) / n
lam_up = max(np.linalg.norm(gr[g_idx == gi]) / np.sqrt(s) for gi, s in enumerate(g_size))
LAMS = np.linspace(lam_up * 0.98, lam_up * 0.02, 80)
lam_sp = None
for lam in LAMS[::-1]:  # 从大到小：组逐个进入
    w = gl_fit(Xz, y - y.mean(), g_idx, g_size, lam)
    k_sel = sum(1 for gi in range(len(g_size)) if np.linalg.norm(w[g_idx == gi]) > 1e-8)
    if k_sel >= 3:
        lam_sp = lam
        break
rm_sp, sel_sp = cv_eval(g_idx, lam_sp)
print(f"稀疏 λ = {lam_sp:.4f} (λ上界={lam_up:.4f}) | CV RMSE = {rm_sp:.2f} | 入选: {sorted(sel_sp)}")

# ── 稳定性选择（稀疏λ, 200次半抽样）──
rng = np.random.default_rng(42)
freq = np.zeros(len(GNAMES))
for _ in range(200):
    sub = rng.choice(n, n // 2, replace=False)
    mu, sd = X[sub].mean(0), X[sub].std(0) + 1e-9
    w = gl_fit((X[sub] - mu) / sd, y[sub] - y[sub].mean(), g_idx, g_size, lam_sp)
    for gi in range(len(GNAMES)):
        if np.linalg.norm(w[g_idx == gi]) > 1e-8:
            freq[gi] += 1
freq /= 200
stab = pd.DataFrame({"element": GNAMES, "freq_sparse": freq.round(3)}).sort_values("freq_sparse", ascending=False)
print("\n稳定性选择（稀疏λ，200次半抽样）:")
print(stab.to_string(index=False))

# ── 置换检验（稀疏λ，此时分组约束真正起作用）──
rng2 = np.random.default_rng(7)
perm = []
N = 300
for i in range(N):
    pp = rng2.permutation(p)
    gidx_p = np.zeros(p, int)
    pos = 0
    for gi, sz in enumerate(g_size.astype(int)):
        gidx_p[pp[pos:pos + sz]] = gi; pos += sz
    perm.append(cv_eval(gidx_p, lam_sp)[0])
perm = np.array(perm)
real = cv_eval(g_idx, lam_sp)[0]
pval = float(np.mean(perm <= real))
print(f"\n置换检验(稀疏λ): 真实={real:.3f} | 随机={perm.mean():.3f}±{perm.std():.3f} | p={pval:.4f}")

# ── 图 Fig5 重制 ──
fig, axes = plt.subplots(1, 3, figsize=(7.08, 2.6))
cols = [VERM, GREEN, ORANGE, SKY, PINK, "#6b7280"]
order = np.argsort(freq)[::-1]
ax = axes[0]
ax.barh([GNAMES[i] for i in order][::-1], freq[order][::-1],
        color=[cols[i] for i in order][::-1], height=0.62)
ax.set_xlabel("Selection frequency (200 subsamples)")
ax.set_xlim(0, 1.05)
ax.set_title("Stability selection (sparse λ)", fontsize=8.5)
ax.spines[["top", "right"]].set_visible(False)
ax.text(-0.15, 1.1, "(A)", transform=ax.transAxes, fontsize=12, fontweight="bold")

ax = axes[1]
comp = pd.read_csv(os.path.join(OUT, "组套索_模型对比.csv"), index_col=0)
ax.bar(np.arange(len(comp)), comp.RMSE.values, color=[BLUE, SKY, VERM, GREEN], width=0.62)
for i, v in enumerate(comp.RMSE.values):
    ax.text(i, v + 0.06, f"{v:.2f}", ha="center", fontsize=7.5)
ax.set_xticks(np.arange(len(comp)))
ax.set_xticklabels([t.replace(" ", "\n") for t in comp.index], fontsize=6.5)
ax.set_ylabel("CV RMSE (years)")
ax.set_ylim(0, comp.RMSE.max() * 1.25)
ax.set_title("Subject-level CV, all models", fontsize=8.5)
ax.spines[["top", "right"]].set_visible(False)
ax.text(-0.15, 1.1, "(B)", transform=ax.transAxes, fontsize=12, fontweight="bold")

ax = axes[2]
ax.hist(perm, bins=25, color="#cbd5e1", edgecolor="white")
ax.axvline(real, color=VERM, lw=1.8)
ax.text(real + perm.std() * 0.3, ax.get_ylim()[1] * 0.86,
        f"TCM grouping\n{real:.2f} y", color=VERM, fontsize=7.5)
ax.set_xlabel("CV RMSE of random groupings")
ax.set_ylabel("Count")
ax.set_title(f"Permutation test at sparse λ (p = {pval:.3f})", fontsize=8.5)
ax.spines[["top", "right"]].set_visible(False)
ax.text(-0.15, 1.1, "(C)", transform=ax.transAxes, fontsize=12, fontweight="bold")
fig.tight_layout(w_pad=2.0)
fig.savefig(os.path.join(FIGDIR, "Fig5_GroupModel.png"))
fig.savefig(os.path.join(FIGDIR, "Fig5_GroupModel.tiff"), pil_kwargs={"compression": "tiff_lzw"})
plt.close(fig)

summary = f"""# 方案① 要素分组稀疏建模 · 最终结果（稀疏λ修正版）

## 稀疏 λ 选择
λ = {lam_sp:.4f}（共识入选 ≤3 组）| CV RMSE = {rm_sp:.2f} 年 | 入选要素: {sorted(sel_sp)}

## 稳定性选择（200 次半抽样）
{stab.to_string(index=False)}

## 模型对比（按人 5 折 × 5 种子，预测最优 λ）
见 组套索_模型对比.csv：LASSO/GroupLasso 11.28 ≈ RF 11.77 > OLS 15.25

## 分组结构置换检验（稀疏λ，300 次随机重分组）
- 真实中医分组 CV RMSE = {real:.3f}
- 随机分组 = {perm.mean():.3f} ± {perm.std():.3f}
- 经验 p = {pval:.4f}
"""
with open(os.path.join(OUT, "组套索_结果摘要.md"), "w", encoding="utf-8") as f:
    f.write(summary)
stab.to_csv(os.path.join(OUT, "组套索_要素入选频率.csv"), index=False, encoding="utf-8-sig")
print("\nFig5 已更新 + 摘要已重写")
