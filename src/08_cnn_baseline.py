# -*- coding: utf-8 -*-
"""
端到端 1D-CNN 基线：原始脉搏周期 → 年龄回归（诚实口径 vs 泄漏口径对比）
服务器环境: Python 3.9 / torch 2.0.0+cu117 / numpy 1.24 / pandas 2.0 / sklearn 1.2

用法:
  1. 将 cnn_data.npz 与本脚本放在同一目录
  2. python cnn_train.py            （默认用 GPU 0；双卡可用 CUDA_VISIBLE_DEVICES=1 指定）
  3. 结果输出到 ./results/：cnn_results.csv（逐折指标）、cnn_predictions.csv（逐受试者预测）、
     cnn_summary.txt（汇总，直接可贴回给 Claude 进论文）

设计要点:
  - 小型 1D-CNN（约 9 万参数），防小样本过拟合
  - Subject-level: StratifiedGroupKFold（按年龄十分位分层、按人分组）×3 种子 —— 诚实口径
  - Cycle-level:   KFold ×3 种子 —— 对齐旧文献口径（用于量化泄漏）
  - 内部早停的验证集同样按人划分（模型选择也不泄漏）
  - 报告 per-cycle 与 per-subject（周期预测取均值）两种粒度
"""
import os, sys, time
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.model_selection import KFold, StratifiedGroupKFold
from sklearn.metrics import r2_score

SEEDS = [0, 1, 2]
N_FOLDS = 5
EPOCHS = 80
PATIENCE = 10
BATCH = 256
LR = 1e-3
WD = 1e-4
DEV = "cuda" if torch.cuda.is_available() else "cpu"

torch.backends.cudnn.benchmark = True
os.makedirs("results", exist_ok=True)
sys.stdout.reconfigure(encoding="utf-8", errors="replace") if hasattr(sys.stdout, "reconfigure") else None

# ═════════ 数据 ═════════
d = np.load("cnn_data.npz", allow_pickle=True)
X, subj, age, sex = d["X"], d["subject"], d["age"], d["sex"]
print(f"数据: {X.shape[0]} 周期 / {len(set(subj.tolist()))} 人 | 设备: {DEV}")
ymu, ysd = age.mean(), age.std()

# 受试者级表（分层用）
sub_df = pd.DataFrame({"subject": subj, "age": age}).groupby("subject", as_index=False).first()
sub_df["age_bin"] = pd.qcut(sub_df.age, 10, labels=False, duplicates="drop")

# ═════════ 模型 ═════════
class PulseCNN(nn.Module):
    def __init__(self):
        super().__init__()
        def block(ci, co):
            return nn.Sequential(
                nn.Conv1d(ci, co, 7, padding=3), nn.BatchNorm1d(co), nn.ReLU(),
                nn.MaxPool1d(2))
        self.backbone = nn.Sequential(block(1, 32), block(32, 64), block(64, 128))
        self.head = nn.Sequential(nn.AdaptiveAvgPool1d(1), nn.Flatten(),
                                  nn.Linear(128, 64), nn.ReLU(), nn.Dropout(0.3),
                                  nn.Linear(64, 1))
    def forward(self, x):
        return self.head(self.backbone(x)).squeeze(-1)

def train_eval(tr_idx, va_idx, te_idx, seed):
    """tr/va/te 均为周期索引；内部验证集已保证按人不与训练重叠（调用方负责）"""
    torch.manual_seed(seed); np.random.seed(seed)
    m = PulseCNN().to(DEV)
    opt = torch.optim.Adam(m.parameters(), lr=LR, weight_decay=WD)
    sch = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.5, patience=4)
    lossf = nn.MSELoss()
    def tensor(idx):
        x = torch.tensor(X[idx], dtype=torch.float32).unsqueeze(1).to(DEV)
        y = torch.tensor((age[idx] - ymu) / ysd, dtype=torch.float32).to(DEV)
        return x, y
    Xtr, ytr = tensor(tr_idx); Xva, yva = tensor(va_idx); Xte, yte = tensor(te_idx)
    best, best_state, bad = 1e9, None, 0
    for ep in range(EPOCHS):
        m.train()
        perm = torch.randperm(len(Xtr), device=DEV)
        for i in range(0, len(Xtr), BATCH):
            b = perm[i:i + BATCH]
            opt.zero_grad()
            loss = lossf(m(Xtr[b]), ytr[b])
            loss.backward(); opt.step()
        m.eval()
        with torch.no_grad():
            vl = lossf(m(Xva), yva).item()
        sch.step(vl)
        if vl < best - 1e-4:
            best, bad = vl, 0
            best_state = {k: v.detach().clone() for k, v in m.state_dict().items()}
        else:
            bad += 1
            if bad >= PATIENCE:
                break
    m.load_state_dict(best_state)
    m.eval()
    with torch.no_grad():
        pred = m(Xte).cpu().numpy() * ysd + ymu
    return pred, yte.cpu().numpy() * ysd + ymu  # 反标准化为年龄

def metrics(y, p):
    e = p - y
    return dict(RMSE=float(np.sqrt(np.mean(e ** 2))), MAE=float(np.mean(np.abs(e))),
                R2=float(r2_score(y, p)))

rows, preds = [], []
t0 = time.time()

# ═════════ 协议1: Subject-level（诚实口径）═════════
for seed in SEEDS:
    sgkf = StratifiedGroupKFold(n_splits=N_FOLDS, shuffle=True, random_state=seed)
    for k, (tr_sub_idx, te_sub_idx) in enumerate(sgkf.split(sub_df[["age_bin"]], sub_df["age_bin"], sub_df["subject"])):
        tr_subs = set(sub_df.subject.iloc[tr_sub_idx])
        te_subs = set(sub_df.subject.iloc[te_sub_idx])
        cyc_tr = np.where(np.isin(subj, list(tr_subs)))[0]
        cyc_te = np.where(np.isin(subj, list(te_subs)))[0]
        # 内部验证集：从训练受试者中抽 10% 的人（模型选择不泄漏）
        va_subs = set(pd.Series(sorted(tr_subs)).sample(frac=0.1, random_state=seed))
        cyc_va = np.where(np.isin(subj, list(va_subs)))[0]
        cyc_tr2 = np.array([i for i in cyc_tr if subj[i] not in va_subs])
        pred, yt = train_eval(cyc_tr2, cyc_va, cyc_te, seed)
        mc = metrics(yt, pred)
        # per-subject 聚合
        pdf = pd.DataFrame({"subject": subj[cyc_te], "y": yt, "p": pred}).groupby("subject").mean()
        ms = metrics(pdf.y.values, pdf.p.values)
        rows.append(dict(protocol="subject-level", seed=seed, fold=k, **{f"cyc_{k2}": v for k2, v in mc.items()},
                         **{f"subj_{k2}": v for k2, v in ms.items()}))
        for s, yy, pp in zip(pdf.index, pdf.y, pdf.p):
            preds.append(dict(protocol="subject-level", seed=seed, fold=k, subject=s,
                              y_true=yy, y_pred=pp, sex=int(pd.Series(sex)[subj == s].iloc[0])))
    print(f"[subject-level seed{seed}] 完成 ({time.time()-t0:.0f}s)")

# ═════════ 协议2: Cycle-level（旧文献口径，量化泄漏）═════════
for seed in SEEDS:
    kf = KFold(n_splits=N_FOLDS, shuffle=True, random_state=seed)
    for k, (tr, te) in enumerate(kf.split(X)):
        va, tr2 = tr[:len(tr)//10], tr[len(tr)//10:]
        pred, yt = train_eval(tr2, va, te, seed)
        mc = metrics(yt, pred)
        rows.append(dict(protocol="cycle-level", seed=seed, fold=k, **{f"cyc_{k2}": v for k2, v in mc.items()}))
        for s, yy, pp in zip(subj[te], yt, pred):
            preds.append(dict(protocol="cycle-level", seed=seed, fold=k, subject=s, y_true=yy, y_pred=pp))
    print(f"[cycle-level seed{seed}] 完成 ({time.time()-t0:.0f}s)")

# ═════════ 汇总 ═════════
res = pd.DataFrame(rows)
res.to_csv("results/cnn_results.csv", index=False)
pd.DataFrame(preds).to_csv("results/cnn_predictions.csv", index=False)
summ = res.groupby("protocol")[["cyc_RMSE", "cyc_R2", "subj_RMSE", "subj_R2"]].agg(["mean", "std"]).round(3)
txt = f"""# 1D-CNN 端到端基线结果
数据: {X.shape[0]} 周期 / {len(set(subj.tolist()))} 人
模型: 3-block 1D-CNN (~90k 参数), Adam 1e-3, 早停 patience={PATIENCE}
协议: 各 {N_FOLDS} 折 × {len(SEEDS)} 种子

{summ.to_string()}

对照（要素参数 RF，来自本地基准）:
  subject-level: 男 RMSE 14.08 (R2 0.03) / 女 11.71 (R2 0.18)
  cycle-level:   男 9.37 (0.63) / 女 6.79 (0.60)
"""
print(txt)
open("results/cnn_summary.txt", "w", encoding="utf-8").write(txt)
print("已保存: results/cnn_results.csv / cnn_predictions.csv / cnn_summary.txt")
