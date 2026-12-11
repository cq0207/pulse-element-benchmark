# -*- coding: utf-8 -*-
"""端到端 1D-CNN 实验的数据准备（本地运行，产出 cnn_data.npz 拷贝到服务器）
流程: 472人原始信号 + 官方onset → SG滤波+基线校正+归一化 → 重采样至200点 → npz
"""
import os, sys, glob, json
import numpy as np, pandas as pd
from scipy.signal import savgol_filter

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
BASE = os.path.dirname(os.path.abspath(__file__))
PART1 = os.path.join(BASE, "..", "第一部分")
OUT = os.path.join(BASE, "输出")
FIX_LEN = 200  # CNN 输入长度（每周期重采样到200点）

def load_onsets(sid):
    f = os.path.join(PART1, "28239251", "Figshare", "SG", f"{sid}.xlsx")
    if not os.path.exists(f):
        return None
    row = pd.read_excel(f, header=None).iloc[1].dropna().tolist()
    return [int(v) for v in row[1:]] if len(row) > 1 else None

def norm_cycle(c):
    if len(c) < 25:
        return None
    w = min(21, len(c) - (1 - len(c) % 2))
    s = savgol_filter(np.asarray(c, float), w, 2)
    s = s - np.linspace(s[0], s[-1], len(s))
    lo, hi = s.min(), s.max()
    if hi - lo < 1e-9:
        return None
    return (s - lo) / (hi - lo)

def resample(c, n=FIX_LEN):
    x0 = np.linspace(0, 1, len(c))
    x1 = np.linspace(0, 1, n)
    return np.interp(x1, x0, c)

raw = json.load(open(os.path.join(PART1, "28239251", "Original_DataSet.json"), encoding="utf-8"))
X, subj, age, sex, sbp, dbp = [], [], [], [], [], []
for rec in raw:
    sid = str(rec["signal_id"])
    onsets = load_onsets(sid)
    if not onsets or len(onsets) < 3:
        continue
    sig = rec["signal"]
    for a, b in zip(onsets[:-1], onsets[1:]):
        if b <= a or b > len(sig) or not (100 <= b - a <= 300):
            continue
        c = norm_cycle(sig[a:b])
        if c is None:
            continue
        X.append(resample(c).astype(np.float32))
        subj.append(sid)
        age.append(rec["age"])
        sex.append(1 if rec["Sex"] == "Male" else 0)
        sbp.append(rec["SBP"])
        dbp.append(rec["DBP"])

X = np.stack(X)
np.savez_compressed(
    os.path.join(OUT, "cnn_data.npz"),
    X=X,                       # (N, 200) float32 归一化周期
    subject=np.array(subj),    # (N,) 受试者ID（按人分割用）
    age=np.array(age, np.float32),
    sex=np.array(sex, np.int64),
    sbp=np.array(sbp, np.float32),
    dbp=np.array(dbp, np.float32),
)
meta = dict(cycles=len(X), subjects=len(set(subj)), fix_len=FIX_LEN,
            age_range=[float(min(age)), float(max(age))])
json.dump(meta, open(os.path.join(OUT, "cnn_data_meta.json"), "w", encoding="utf-8"),
          ensure_ascii=False, indent=1)
print(f"完成: {meta}")
print(f"文件: {os.path.join(OUT, 'cnn_data.npz')} ({os.path.getsize(os.path.join(OUT, 'cnn_data.npz'))//1024} KB)")
