# -*- coding: utf-8 -*-
"""
第七步（方案①）：要素分组稀疏建模 Group-Lasso
1) 组套索（FISTA proximal gradient 自实现）——变量选择发生在"要素"层级
2) 稳定性选择（100 次半抽样）→ 各要素入选频率
3) 分组结构置换检验（200 次随机重分组）→ "中医要素结构是否与预测结构对齐"
4) 全程按人 5 折交叉验证（与论文泄漏主张一致）
"""
import os, sys, json
import numpy as np, pandas as pd
from sklearn.linear_model import LinearRegression, LassoCV
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import KFold, train_test_split
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "font.size": 9, "axes.labelsize": 9, "xtick.labelsize": 8, "ytick.labelsize": 8,
    "axes.linewidth": 0.8, "figure.dpi": 300, "savefig.dpi": 300, "savefig.bbox": "tight",
})
BLUE, VERM, GREEN, PINK, ORANGE, SKY, BLACK = ("#0072B2", "#D55E00", "#009E73",
                                               "#CC79A7", "#E69F00", "#56B4E9", "#111111")
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
BASE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(BASE, "输出")
FIGDIR = os.path.join(BASE, "投稿包", "figures")

# ═════════ 数据与要素分组 ═════════
g = pd.read_csv(os.path.join(OUT, "扩样_受试者参数_472.csv"))
GROUPS = {  # 中医要素 → 参数
    "Tension 形·紧张度": ["h2_h1", "h3_h1"],
    "Smoothness 形·流利度": ["h5_h1", "dicrotic_amp", "h4_h1"],
    "Width 形·宽度": ["w_t"],
    "Rate 数": ["HR_rel"],
    "Force 势": ["t1_t"],
    "Clinical 临床对照": ["SBP", "DBP"],
}
FEATS = [f for fs in GROUPS.values() for f in fs]
g_idx = np.concatenate([[gi] * len(fs) for gi, fs in enumerate(GROUPS.values())]).astype(int)
g_size = np.array([len(fs) for fs in GROUPS.values()], dtype=float)
GNAMES = list(GROUPS.keys())
X = g[FEATS].values.astype(float)
y = g["age"].values.astype(float)
n, p = X.shape
print(f"n={n} 受试者, {p} 参数, {len(GROUPS)} 组（{', '.join(f'{k}:{len(v)}' for k, v in GROUPS.items())}）")

# ═════════ 组套索核心（FISTA）═════════
def group_lasso_fit(Xs, yc, groups, sizes, lam, n_iter=600, tol=1e-7):
    """Xs 已标准化, yc 已中心化。返回系数 w。惩罚: lam * Σ sqrt(p_g) ||w_g||2"""
    L = np.linalg.norm(Xs, 2) ** 2 / len(yc)
    t = 1.0
    w = np.zeros(Xs.shape[1])
    v = w.copy()
    key = lam * np.sqrt(sizes)
    for _ in range(n_iter):
        grad = Xs.T @ (Xs @ v - yc) / len(yc)
        z = v - grad / L
        w_new = np.zeros_like(w)
        for gi in range(len(sizes)):
            m = groups == gi
            wg = z[m]
            nrm = np.linalg.norm(wg)
            if nrm > key[gi]:
                w_new[m] = (1 - key[gi] / nrm) * wg
        t_new = (1 + np.sqrt(1 + 4 * t * t)) / 2
        v = w_new + ((t - 1) / t_new) * (w_new - w)
        if np.max(np.abs(w_new - w)) < tol:
            w = w_new
            break
        w, t = w_new, t_new
    return w

def cv_eval(Xall, yall, groups, sizes, lam, k=5, seed=0, ret_pred=False):
    """按人行(=受试者)的 K 折 CV，返回 RMSE/R2 及选组集合"""
    kf = KFold(n_splits=k, shuffle=True, random_state=seed)
    preds = np.zeros_like(yall)
    sel = []
    for tr, te in kf.split(Xall):
        mu, sd = Xall[tr].mean(0), Xall[tr].std(0) + 1e-9
        Xtr = (Xall[tr] - mu) / sd
        Xte = (Xall[te] - mu) / sd
        ym = yall[tr].mean()
        w = group_lasso_fit(Xtr, yall[tr] - ym, groups, sizes, lam)
        preds[te] = Xte @ w + ym
        sel.append({gi for gi in range(len(sizes)) if np.linalg.norm(w[groups == gi]) > 1e-8})
    rmse = float(np.sqrt(np.mean((yall - preds) ** 2)))
    ss = 1 - np.sum((yall - preds) ** 2) / np.sum((yall - yall.mean()) ** 2)
    common = set.intersection(*sel) if sel else set()
    if ret_pred:
        return rmse, ss, common, preds
    return rmse, ss, common

# λ 路径（相对最大 λ：max λ 以下全部归零）
lam_max = np.sqrt(n)
LAMS = lam_max * np.logspace(-3.3, -0.3, 25)

# ═════════ 1) λ 路径（5 折×5 重复）═════════
print("\n== 1) 组套索 λ 路径（按人 5 折 × 5 种子）==")
path = []
for lam in LAMS:
    rs = [cv_eval(X, y, g_idx, g_size, lam, seed=s)[:3] for s in range(5)]
    consensus_all = set(range(len(GNAMES)))
    for r in rs:
        consensus_all &= r[2]
    path.append((lam, np.mean([r[0] for r in rs]),
                 ";".join(GNAMES[i] for i in sorted(consensus_all)) or "—",
                 np.mean([len(r[2]) for r in rs])))
path_df = pd.DataFrame(path, columns=["lambda", "RMSE", "consensus_groups", "n_consensus"])
best = path_df.loc[path_df.RMSE.idxmin()]
print(path_df.round(4).to_string(index=False))
print(f"\n最优 λ={best['lambda']:.4f} | CV RMSE={best.RMSE:.2f} | 共识入选组数={best.n_consensus:.0f}")
lam_sel = best["lambda"]

# ═════════ 2) 稳定性选择 ═════════
print("\n== 2) 稳定性选择（100 次半抽样）==")
rng = np.random.default_rng(42)
freq = np.zeros(len(GNAMES))
N_SUB = 100
for _ in range(N_SUB):
    sub = rng.choice(n, n // 2, replace=False)
    mu, sd = X[sub].mean(0), X[sub].std(0) + 1e-9
    w = group_lasso_fit((X[sub] - mu) / sd, y[sub] - y[sub].mean(), g_idx, g_size, lam_sel)
    for gi in range(len(GNAMES)):
        if np.linalg.norm(w[g_idx == gi]) > 1e-8:
            freq[gi] += 1
freq /= N_SUB
stab = pd.DataFrame({"element": GNAMES, "selection_frequency": freq.round(3)})
stab.to_csv(os.path.join(OUT, "组套索_要素入选频率.csv"), index=False, encoding="utf-8-sig")
print(stab.to_string(index=False))

# ═════════ 3) 模型对比（同按人 CV 口径）═════════
print("\n== 3) 模型对比（按人 5 折 × 5 种子）==")
def cv_model(fit_predict, k=5, seeds=range(5)):
    rs, r2s = [], []
    for s in seeds:
        kf = KFold(n_splits=k, shuffle=True, random_state=s)
        pr = np.zeros_like(y)
        for tr, te in kf.split(X):
            pr[te] = fit_predict(X[tr], y[tr], X[te])
        rs.append(np.sqrt(np.mean((y - pr) ** 2)))
        r2s.append(1 - np.sum((y - pr) ** 2) / np.sum((y - y.mean()) ** 2))
    return np.mean(rs), np.mean(r2s)

def fp_ols(Xtr, ytr, Xte):
    m = LinearRegression().fit(Xtr, ytr)
    return m.predict(Xte)
def fp_lasso(Xtr, ytr, Xte):
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-9
    m = LassoCV(cv=5, random_state=0).fit((Xtr - mu) / sd, ytr)
    return m.predict((Xte - mu) / sd)
def fp_gl(Xtr, ytr, Xte):
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-9
    w = group_lasso_fit((Xtr - mu) / sd, ytr - ytr.mean(), g_idx, g_size, lam_sel)
    return (Xte - mu) / sd @ w + ytr.mean()
def fp_rf(Xtr, ytr, Xte):
    return RandomForestRegressor(n_estimators=100, max_depth=25, random_state=42).fit(Xtr, ytr).predict(Xte)

comp = {}
for nm, fp in [("OLS 全特征", fp_ols), ("LASSO 特征级", fp_lasso),
               ("GroupLasso 要素级", fp_gl), ("RandomForest", fp_rf)]:
    comp[nm] = cv_model(fp)
comp_df = pd.DataFrame(comp, index=["RMSE", "R2"]).T.round(3)
comp_df.to_csv(os.path.join(OUT, "组套索_模型对比.csv"), encoding="utf-8-sig")
print(comp_df.to_string())

# ═════════ 4) 分组结构置换检验 ═════════
print("\n== 4) 分组结构置换检验（200 次随机重分组，λ=最优）==")
N_PERM = 200
perm_rmse = []
rng2 = np.random.default_rng(7)
for i in range(N_PERM):
    perm = rng2.permutation(p)
    gidx_p = np.zeros(p, dtype=int)
    pos = 0
    for gi, sz in enumerate(g_size.astype(int)):
        gidx_p[perm[pos:pos + sz]] = gi
        pos += sz
    r = cv_eval(X, y, gidx_p, g_size, lam_sel, seed=0)[0]
    perm_rmse.append(r)
perm_rmse = np.array(perm_rmse)
real_rmse = cv_eval(X, y, g_idx, g_size, lam_sel, seed=0)[0]
pval = float(np.mean(perm_rmse <= real_rmse))
print(f"真实分组 CV RMSE = {real_rmse:.3f}")
print(f"随机分组 RMSE: 均值 {perm_rmse.mean():.3f} ± {perm_rmse.std():.3f} | "
      f"范围 [{perm_rmse.min():.3f}, {perm_rmse.max():.3f}]")
print(f"置换检验 p 值 = {pval:.4f}（真实分组是否优于随机分组）")

# ═════════ 图 Fig5 ═════════
fig, axes = plt.subplots(1, 3, figsize=(7.08, 2.6))
colors_g = [VERM, GREEN, ORANGE, SKY, PINK, "#6b7280"]
ax = axes[0]
order = np.argsort(freq)[::-1]
ax.barh([GNAMES[i] for i in order][::-1], freq[order][::-1],
        color=[colors_g[i] for i in order][::-1], height=0.62)
ax.set_xlabel("Selection frequency (100 subsamples)")
ax.set_xlim(0, 1.05)
ax.set_title("Stability selection of elements", fontsize=8.5)
ax.spines[["top", "right"]].set_visible(False)
ax.text(-0.15, 1.08, "(A)", transform=ax.transAxes, fontsize=12, fontweight="bold")

ax = axes[1]
names = list(comp_df.index)
vals = comp_df.RMSE.values
ax.bar(np.arange(len(names)), vals, color=[BLUE, SKY, VERM, GREEN], width=0.62)
for i, v in enumerate(vals):
    ax.text(i, v + 0.06, f"{v:.2f}", ha="center", fontsize=7.5)
ax.set_xticks(np.arange(len(names)))
ax.set_xticklabels([n.replace(" ", "\n") for n in names], fontsize=7)
ax.set_ylabel("CV RMSE (years)")
ax.set_ylim(0, vals.max() * 1.25)
ax.set_title("Subject-level 5-fold CV", fontsize=8.5)
ax.spines[["top", "right"]].set_visible(False)
ax.text(-0.15, 1.08, "(B)", transform=ax.transAxes, fontsize=12, fontweight="bold")

ax = axes[2]
ax.hist(perm_rmse, bins=24, color="#cbd5e1", edgecolor="white")
ax.axvline(real_rmse, color=VERM, lw=1.8)
ax.text(real_rmse, ax.get_ylim()[1] * 0.92, f"TCM grouping\nRMSE {real_rmse:.2f}",
        color=VERM, fontsize=7.5, ha="left")
ax.set_xlabel("CV RMSE of random groupings")
ax.set_ylabel("Count")
ax.set_title(f"Grouping permutation test (p = {pval:.3f})", fontsize=8.5)
ax.spines[["top", "right"]].set_visible(False)
ax.text(-0.15, 1.08, "(C)", transform=ax.transAxes, fontsize=12, fontweight="bold")

fig.tight_layout(w_pad=2.0)
fig.savefig(os.path.join(FIGDIR, "Fig5_GroupModel.png"))
fig.savefig(os.path.join(FIGDIR, "Fig5_GroupModel.tiff"), pil_kwargs={"compression": "tiff_lzw"})
plt.close(fig)

# ═════════ 结果存档 ═════════
summary = f"""# 方案① 要素分组稀疏建模结果（step7）

## λ 路径
最优 λ = {best['lambda']:.4f}，CV RMSE = {best.RMSE:.2f} 年，共识入选 {best.n_consensus:.0f} 组

## 稳定性选择（要素入选频率）
{stab.to_string(index=False)}

## 模型对比（按人 5 折 × 5 种子）
{comp_df.to_string()}

## 分组结构置换检验
- 真实（中医要素）分组 CV RMSE = {real_rmse:.3f}
- 200 次随机重分组 RMSE = {perm_rmse.mean():.3f} ± {perm_rmse.std():.3f}
- 经验 p 值 = {pval:.4f}
"""
with open(os.path.join(OUT, "组套索_结果摘要.md"), "w", encoding="utf-8") as f:
    f.write(summary)
print("\n已保存: Fig5_GroupModel.png/.tiff + 组套索_*.csv + 组套索_结果摘要.md")
