# -*- coding: utf-8 -*-
"""
第四步：扩样管线——处理 472 人原始信号（周期起点用 SG 文件夹的官方标注）
流程: 官方onset分段 → SG滤波 → 基线校正+归一化 → 检测5特征点 → 质控 → 要素参数
验证: 151人有官方清洗版 → 对比我的特征点/参数与官方一致性
"""
import os, json, glob, sys
import numpy as np
import pandas as pd
from scipy.signal import savgol_filter, find_peaks
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

BASE = os.path.dirname(os.path.abspath(__file__))
PART1 = os.environ.get("PULSE_DATA_ROOT", os.path.join(BASE, "..", "data"))
OUT = os.path.join(BASE, "输出")
os.makedirs(OUT, exist_ok=True)

# ---------- 工具 ----------
def load_onsets(subject_id):
    f = os.path.join(PART1, "28239251", "Figshare", "SG", f"{subject_id}.xlsx")
    if not os.path.exists(f):
        return None
    xl = pd.read_excel(f, header=None)
    row = xl.iloc[1].dropna().tolist()
    return [int(v) for v in row[1:]] if len(row) > 1 else None

def norm_cycle(c):
    """SG滤波 → 线性基线校正 → min-max归一化"""
    if len(c) < 25:
        return None
    w = min(21, len(c) - (1 - len(c) % 2))
    s = savgol_filter(np.asarray(c, float), w, 2)
    base = np.linspace(s[0], s[-1], len(s))
    s = s - base
    lo, hi = s.min(), s.max()
    if hi - lo < 1e-9:
        return None
    return (s - lo) / (hi - lo)

def detect_points(sig):
    """检测5特征点 [S,P1,T,D,W]（归一化周期内）——对齐官方约定:
    D=降中峡(0.30-0.48n 的首个显著极小), W=重搏波(D后局部极大), T=重搏前波(S与D间极大)"""
    n = len(sig)
    S = int(np.argmax(sig[: int(n * 0.45)]))
    if sig[S] < 0.5:
        return None
    # D 降中峡：0.28n-0.50n 内第一个"够深"(值<0.75)的局部极小；找不到则取窗口最小
    lo, hi = int(n * 0.28), int(n * 0.50)
    inv = -sig[lo:hi]
    pk, _ = find_peaks(inv, prominence=0.04)
    D = None
    for k in pk:
        if sig[lo + k] < 0.75:
            D = lo + k
            break
    if D is None:
        D = lo + int(np.argmin(sig[lo:hi]))
    # W 重搏波：D 后 (D+2, D+0.28n) 内局部极大；找不到取窗口最大
    hi_w = min(D + int(n * 0.28), n - 2)
    seg = sig[D + 2: hi_w]
    if len(seg) < 3:
        return None
    pk2, _ = find_peaks(seg, prominence=0.02)
    W = (D + 2 + int(pk2[0]) if len(pk2) else D + 2 + int(np.argmax(seg)))
    # T 重搏前波：S 与 D 之间的局部极大（偏早取第一个峰，官方约0.29n）
    lo_t, hi_t = S + max(3, int(n * 0.08)), D - 2
    if hi_t - lo_t < 3:
        return None
    segt = sig[lo_t:hi_t]
    pkt, _ = find_peaks(segt, prominence=0.02)
    T = (lo_t + int(pkt[0]) if len(pkt) else lo_t + int(np.argmax(segt)))
    # P1：S 与 T 之间的局部极小
    lo1, hi1 = S + 2, T - 1
    if hi1 - lo1 < 2:
        P1 = S + max(2, int(n * 0.06))
    else:
        P1 = lo1 + int(np.argmin(sig[lo1:hi1]))
    pts = [S, P1, T, D, W]
    if not (S < P1 < T < D < W):
        return None
    return pts

def cycle_params(sig, pts):
    n = len(sig)
    S, P1, T, D, W = pts
    h1, h2, h3, h4, h5 = sig[S], sig[P1], sig[T], sig[D], sig[W]
    half = h1 / 2
    w = next((k for k in range(S, n) if sig[k] < half), 0)
    return dict(n_pts=n, h2_h1=h2 / h1, h3_h1=h3 / h1, h4_h1=h4 / h1,
                h5_h1=h5 / h1, dicrotic_amp=h5 - h4, w_t=w / n if w else np.nan,
                t1_t=S / n, t4_t=D / n, HR_rel=1.0 / n)

# ---------- 主流程 ----------
raw = json.load(open(os.path.join(PART1, "28239251", "Original_DataSet.json"), encoding="utf-8"))
released = json.load(open(os.path.join(PART1, "28239251", "Figshare", "Post-Processing_DataSet.json"), encoding="utf-8"))
rel_subj = {}
for r in released:
    rel_subj.setdefault(str(r["signal_id"]).split("_")[0], []).append(r)

rows, val_pairs, used_subj = [], [], 0
for rec in raw:
    sid = str(rec["signal_id"])
    onsets = load_onsets(sid)
    sig_flat = rec["signal"]
    if not onsets or len(onsets) < 3:
        continue
    cyc_rows = []
    for a, b in zip(onsets[:-1], onsets[1:]):
        if b <= a or b > len(sig_flat):
            continue
        c = norm_cycle(sig_flat[a:b])
        if c is None:
            continue
        n = len(c)
        if not (100 <= n <= 300):
            continue
        pts = detect_points(c)
        if pts is None:
            continue
        p = cycle_params(c, pts)
        p.update(subject=sid, Sex=rec["Sex"], age=rec["age"], BMI=rec["BMI"],
                 SBP=rec["SBP"], DBP=rec["DBP"], cycle_start=a)
        p["_pts_norm"] = [round(x / n, 3) for x in pts]
        cyc_rows.append(p)
    if len(cyc_rows) >= 2:
        rows.extend(cyc_rows)
        used_subj += 1
        if sid in rel_subj:  # 验证对：我的中位位置 vs 官方
            rel_pts = np.median([[fp / len(r["signal_Normalized"]) for fp in r["feature_points"]]
                                 for r in rel_subj[sid]], axis=0)
            my_pts = np.median([r["_pts_norm"] for r in cyc_rows], axis=0)
            val_pairs.append((sid, my_pts, rel_pts))

print(f"扩样完成: {used_subj}/472 人（官方onset+自动特征点）")

# ---------- 验证：位置级 + 参数级 ----------
if val_pairs:
    mine = np.array([m for _, m, _ in val_pairs])
    theirs = np.array([t for _, _, t in val_pairs])
    print(f"\n== 位置级验证（{len(val_pairs)} 名重叠受试者，占周期比例）==")
    names = ["P0主波", "P1", "P2前波", "P3降中峡", "P4重搏波"]
    for i, nm in enumerate(names):
        mae = np.abs(mine[:, i] - theirs[:, i]).mean()
        r = np.corrcoef(mine[:, i], theirs[:, i])[0, 1]
        print(f"  {nm}: MAE={mae:.3f} r={r:.3f}")

# ---------- 受试者级参数表 ----------
df = pd.DataFrame(rows)
df.drop(columns=["_pts_norm"]).to_csv(os.path.join(OUT, "扩样_全周期参数.csv"), index=False, encoding="utf-8-sig")
g = df.groupby(["subject", "Sex", "age", "BMI", "SBP", "DBP"], as_index=False).mean(numeric_only=True)
g["HR_bpm"] = g["HR_rel"] * 60 * (1.0 / g["HR_rel"].median()) * (75 / 60)  # 锚定75bpm
g.round(4).to_csv(os.path.join(OUT, "扩样_受试者参数_472.csv"), index=False, encoding="utf-8-sig")
print(f"\n受试者参数表: {len(g)} 人 → 输出/扩样_受试者参数_472.csv")

# 参数级验证：同一批重叠受试者，我的参数 vs 官方参数
if val_pairs:
    val_ids = set(v for v, _, _ in val_pairs)
    my_g = g.set_index("subject").loc[sorted(val_ids)]
    rel_rows = []
    for r in released:
        sid = str(r["signal_id"]).split("_")[0]
        if sid not in val_ids:
            continue
        sig = np.asarray(r["signal_Normalized"], float)
        n = len(sig)
        fp = [min(int(round(p)), n - 1) for p in r["feature_points"]]
        if len(fp) < 5 or n < 60:
            continue
        rel_rows.append(cycle_params(sig, fp) | dict(subject=sid))
    off_g = pd.DataFrame(rel_rows).groupby("subject").mean(numeric_only=True)
    common = ["h2_h1", "h3_h1", "h4_h1", "h5_h1", "dicrotic_amp", "w_t", "t1_t", "t4_t"]
    print(f"\n== 参数级验证（n={len(off_g)}：同一受试者，我的管线 vs 官方标注）==")
    for c in common:
        both = pd.concat([my_g[c], off_g[c]], axis=1, keys=["mine", "official"]).dropna()
        r2 = both["mine"].corr(both["official"])
        print(f"  {c:14s}: r={r2:.3f} (n={len(both)})")

# ---------- 与226人版合并后的相关性 ----------
a = json.load(open(os.path.join(PART1, "28287185", "Post-Processing_DataSet.json"), encoding="utf-8"))
arows = []
for r in a:
    sig = np.asarray(r["signal_Normalized"], float)
    n = len(sig)
    fp = [min(int(round(p)), n - 1) for p in r["feature_points"]]
    if len(fp) < 5 or n < 60:
        continue
    S, P1, T, D, W = fp
    h1 = sig[S]
    p = cycle_params(sig, fp)
    p.update(subject=str(r["signal_id"]).split("_")[0], Sex=r["Sex"], age=r["age"],
             BMI=r["BMI"], SBP=r["SBP"], DBP=r["DBP"])
    arows.append(p)
ga = pd.DataFrame(arows).groupby(["subject", "Sex", "age", "BMI", "SBP", "DBP"], as_index=False).mean(numeric_only=True)

PARAMS = ["h2_h1", "h3_h1", "h4_h1", "h5_h1", "dicrotic_amp", "w_t", "t1_t", "t4_t"]
# 注意：A(226人) ⊂ B(472人)，二者不能合并——A作为官方标注验证组，B为全量主分析组
for nm, gg in [("官方标注组_226人", ga), ("全量管线组_471人", g)]:
    c = gg[PARAMS + ["age", "SBP", "DBP"]].corr(numeric_only=True).loc[PARAMS, ["age", "SBP", "DBP"]].round(3)
    print(f"\n== {nm} (n={len(gg)}) 与年龄/血压相关 ==")
    print(c.to_string())
    c.to_csv(os.path.join(OUT, f"相关矩阵_{nm}.csv"), encoding="utf-8-sig")

# ---------- 471人主分析组：参考范围 + 图 ----------
g["年龄段"] = pd.cut(g["age"], [15, 30, 40, 50, 60, 90], labels=["16-30", "31-40", "41-50", "51-60", "61+"])
ref = g.groupby("年龄段", observed=True)[PARAMS + ["HR_bpm"]].quantile([0.05, 0.25, 0.5, 0.75, 0.95]).unstack()
ref.round(3).to_csv(os.path.join(OUT, "脉象要素参考范围_471人主组.csv"), encoding="utf-8-sig")
print("\n== 471人组 · 分年龄段中位数 ==")
print(g.groupby("年龄段", observed=True)[["h2_h1", "h3_h1", "h4_h1", "h5_h1", "dicrotic_amp", "HR_bpm"]].median().round(3).to_string())

fig, axes = plt.subplots(2, 3, figsize=(16, 9))
cols = [("#2563eb", "h2_h1", "h2/h1 紧张度"), ("#0891b2", "h3_h1", "h3/h1 重搏前波比"),
        ("#059669", "dicrotic_amp", "重搏波振幅 流利度"), ("#d97706", "h5_h1", "h5/h1"),
        ("#dc2626", "h4_h1", "h4/h1 降中峡比"), ("#7c3aed", "w_t", "w/t 主波相对宽")]
for ax, (c, p, ttl) in zip(axes.flat, cols):
    ax.scatter(g["age"], g[p], s=10, alpha=0.4, c=c)
    z = np.polyfit(g["age"], g[p], 1)
    xs = np.linspace(g["age"].min(), g["age"].max(), 50)
    ax.plot(xs, np.polyval(z, xs), "r--", lw=2)
    ax.set_title(f"{ttl} vs 年龄 (r={g['age'].corr(g[p]):.3f})", fontsize=11)
    ax.set_xlabel("年龄")
fig.suptitle(f"脉象要素量化 · 471人全量管线组（官方onset + 自动特征点）", fontsize=14)
fig.tight_layout()
fig.savefig(os.path.join(OUT, "471人全量_脉象要素.png"), dpi=150)
print("\n已保存: 471人全量_脉象要素.png / 脉象要素参考范围_471人主组.csv")
