# -*- coding: utf-8 -*-
"""
第五步：血管年龄基线对比（论文核心实验）
A. 复现官方管线（他们的15+2特征 · 按周期 · PCA · 6模型）
B. 我的脉象要素参数（同协议 + 更严格的按人分割变体）
C. 混合特征（官方+要素）
D. 要素重要性（可解释性）
"""
import os, json, sys
import numpy as np
import pandas as pd
from scipy.integrate import simpson
from sklearn.linear_model import LinearRegression, Lasso
from sklearn.ensemble import RandomForestRegressor
from sklearn.svm import SVR
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from xgboost import XGBRegressor

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
BASE = os.path.dirname(os.path.abspath(__file__))
PART1 = os.environ.get("PULSE_DATA_ROOT", os.path.join(BASE, "..", "data"))
OUT = os.path.join(BASE, "输出")
RS = 42

def metrics(y, p):
    return dict(RMSE=np.sqrt(mean_squared_error(y, p)),
                MAE=mean_absolute_error(y, p), R2=r2_score(y, p), R=np.corrcoef(y, p)[0, 1])

def run_models(X, y, pca=True, tag=""):
    """官方协议: PCA95% → 70/30 → 6模型"""
    if pca:
        Xs = StandardScaler().fit_transform(X)
        Xp = PCA(n_components=0.95, random_state=RS).fit_transform(Xs)
    else:
        Xp = X
    Xtr, Xte, ytr, yte = train_test_split(Xp, y, test_size=0.3, random_state=RS)
    res = {}
    models = {
        "MLR": LinearRegression(),
        "LASSO": GridSearchCV(Lasso(), {"alpha": [0.001, 0.01, 0.1, 1, 10]}, cv=5),
        "SVR": SVR(C=1.0, epsilon=0.1),
        "RF": RandomForestRegressor(n_estimators=100, max_depth=25, random_state=RS),
        "XGBoost": XGBRegressor(n_estimators=100, max_depth=6, learning_rate=0.1,
                                random_state=RS, verbosity=0),
    }
    for nm, m in models.items():
        m.fit(Xtr, ytr)
        res[nm] = metrics(yte, m.predict(Xte))
    return res

# ════════ 数据准备 ════════
# 官方清洗版（按周期，226人 1364周期）
off = json.load(open(os.path.join(PART1, "28287185", "Post-Processing_DataSet.json"), encoding="utf-8"))
off_rows = []
for r in off:
    sig = r["signal_Normalized"]
    n = len(sig)
    fp = list(map(int, r["feature_points"]))
    if len(fp) < 5 or n < 60:
        continue
    # 官方15特征（复刻 getfeature）
    f = [fp[2] - fp[0], fp[0], fp[3], n - fp[3],
         sig[fp[1]], sig[fp[2]], sig[fp[3]], sig[fp[4]] - sig[fp[3]],
         sig[fp[2]] / sig[fp[0]], sig[fp[3]] / sig[fp[0]], (sig[fp[4]] - sig[fp[3]]) / sig[fp[0]],
         simpson(sig, dx=1), simpson(sig[:fp[3]], dx=1), simpson(sig[fp[3]:], dx=1)]
    vw = 0
    inv = -np.abs(np.asarray(sig) - 0.75)
    pk = np.argsort(inv)[-2:] if len(inv) > 2 else [0, 1]
    f.append(abs(int(pk[0]) - int(pk[1])))
    off_rows.append(f + [r["DBP"], r["SBP"], r["age"], r["Sex"],
                          str(r["signal_id"]).split("_")[0]])
off_df = pd.DataFrame(off_rows, columns=[f"F{i+1}" for i in range(15)] +
                      ["DBP", "SBP", "age", "Sex", "subject"])
OFF_FEATURES = [f"F{i+1}" for i in range(15)] + ["DBP", "SBP"]

# 我的要素参数（按周期，471人）
mine_cyc = pd.read_csv(os.path.join(OUT, "扩样_全周期参数.csv"))
MINE_FEATURES = ["h2_h1", "h3_h1", "h4_h1", "h5_h1", "dicrotic_amp", "w_t", "t1_t", "t4_t"]
# 我的受试者级
mine_sub = pd.read_csv(os.path.join(OUT, "扩样_受试者参数_472.csv"))

# ════════ A. 复现官方（按周期）════════
print("═" * 62)
print("A. 复现官方管线（15+2特征 · 按周期 · PCA95% · 70/30）")
print("═" * 62)
for sex in ["Male", "Female"]:
    d = off_df[off_df.Sex == sex]
    res = run_models(d[OFF_FEATURES].values, d["age"].values)
    print(f"\n[{sex}] n={len(d)} 周期")
    for nm, m in res.items():
        print(f"  {nm:8s} RMSE={m['RMSE']:5.2f}  MAE={m['MAE']:5.2f}  R2={m['R2']:.3f}")
print("\n（论文参考值: RF-Male RMSE 7.33 年）")

# ════════ B. 我的要素参数 ════════
print("\n" + "═" * 62)
print("B. 脉象要素参数（8要素+血压 · 同协议）")
print("═" * 62)
FEATS_B = MINE_FEATURES + ["DBP", "SBP"]
# B1 按周期（对齐官方口径）
for sex in ["Male", "Female"]:
    d = mine_cyc[mine_cyc.Sex == sex]
    res = run_models(d[FEATS_B].values, d["age"].values)
    print(f"\n[B1按周期 {sex}] n={len(d)}")
    for nm, m in res.items():
        print(f"  {nm:8s} RMSE={m['RMSE']:5.2f}  MAE={m['MAE']:5.2f}  R2={m['R2']:.3f}")
# B2 按人分割（更严格：同一人的周期不跨 train/test）
print("\n[B2 按人分割（严格，无泄漏）]")
for sex in ["Male", "Female"]:
    d = mine_sub[mine_sub.Sex == sex]
    sub_tr, sub_te = train_test_split(d["subject"].unique(), test_size=0.3, random_state=RS)
    cyc_tr = mine_cyc[mine_cyc.subject.isin(sub_tr) & (mine_cyc.Sex == sex)]
    cyc_te = mine_cyc[mine_cyc.subject.isin(sub_te) & (mine_cyc.Sex == sex)]
    res = {}
    models = {
        "RF": RandomForestRegressor(n_estimators=100, max_depth=25, random_state=RS),
        "XGBoost": XGBRegressor(n_estimators=100, max_depth=6, learning_rate=0.1,
                                random_state=RS, verbosity=0),
        "MLR": LinearRegression(),
    }
    for nm, m in models.items():
        m.fit(cyc_tr[FEATS_B], cyc_tr["age"])
        res[nm] = metrics(cyc_te["age"].values, m.predict(cyc_te[FEATS_B]))
    print(f"\n[{sex}] 训练{len(sub_tr)}人 测试{len(sub_te)}人")
    for nm, m in res.items():
        print(f"  {nm:8s} RMSE={m['RMSE']:5.2f}  MAE={m['MAE']:5.2f}  R2={m['R2']:.3f}")

# ════════ C. 混合特征（官方F1-15 + 我的8要素）════════
print("\n" + "═" * 62)
print("C. 混合特征（官方15 + 要素8 + 血压）")
print("═" * 62)
# 官方按周期表加我的要素（同一周期可由 subject+cycle 对齐——用 subject 级近似合并）
mine_sub_f = mine_sub.rename(columns={c: f"M_{c}" for c in MINE_FEATURES})[["subject"] + [f"M_{c}" for c in MINE_FEATURES]]
mine_sub_f["subject"] = mine_sub_f["subject"].astype(str)
off_df["subject"] = off_df["subject"].astype(str)
mix = off_df.merge(mine_sub_f, on="subject", how="inner")
MIX_FEATURES = OFF_FEATURES + [f"M_{c}" for c in MINE_FEATURES]
for sex in ["Male", "Female"]:
    d = mix[mix.Sex == sex]
    if len(d) < 50:
        continue
    res = run_models(d[MIX_FEATURES].values, d["age"].values)
    print(f"\n[{sex}] n={len(d)}")
    for nm, m in res.items():
        print(f"  {nm:8s} RMSE={m['RMSE']:5.2f}  MAE={m['MAE']:5.2f}  R2={m['R2']:.3f}")

# ════════ D. 要素重要性（可解释性，XGBoost 直接建模无PCA）════════
print("\n" + "═" * 62)
print("D. 要素重要性（全样本 471人 · 受试者级 · XGBoost）")
print("═" * 62)
imp_all = {}
for sex in ["Male", "Female"]:
    d = mine_sub[mine_sub.Sex == sex]
    Xtr, Xte, ytr, yte = train_test_split(d[FEATS_B], d["age"], test_size=0.3, random_state=RS)
    xgb = XGBRegressor(n_estimators=100, max_depth=6, learning_rate=0.1, random_state=RS, verbosity=0)
    xgb.fit(Xtr, ytr)
    m = metrics(yte.values, xgb.predict(Xte))
    print(f"\n[{sex}] n={len(d)}  XGBoost(无PCA)  RMSE={m['RMSE']:.2f}  R2={m['R2']:.3f}")
    imp = pd.Series(xgb.feature_importances_, index=FEATS_B).sort_values(ascending=False)
    print("  要素重要性排序:")
    for k, v in imp.items():
        print(f"    {k:14s} {v:.3f}")
    imp_all[sex] = imp
pd.DataFrame(imp_all).round(4).to_csv(os.path.join(OUT, "要素重要性_XGBoost.csv"), encoding="utf-8-sig")
print("\n已保存: 要素重要性_XGBoost.csv")
