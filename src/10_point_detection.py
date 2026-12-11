# -*- coding: utf-8 -*-
"""
关键点检测工具（独立版）—— 用于自采压力传感器脉波数据
用法:
    from 关键点检测工具 import analyze_signal, plot_cycles
    result = analyze_signal(signal, fs=1000)     # signal: 一维数组(伏特/计数均可), fs: 采样率
    print(result)                                 # 每周期一行参数表(DataFrame)
    plot_cycles(signal, fs=1000, n=4)             # 可视化前4个周期的关键点
依赖: numpy scipy pandas matplotlib
"""
import numpy as np, pandas as pd
from scipy.signal import savgol_filter, find_peaks

def _sg_window(n, fs):
    """窗宽 ≈ 周期长度的12%，奇数化，不小于7"""
    est_cycle = fs * 0.8  # 假设心率~75bpm
    w = int(round(est_cycle * 0.12))
    w = max(7, w if w % 2 == 1 else w + 1)
    return min(w, n - 1 if n % 2 == 1 else n - 2)

def segment_cycles(sig, fs):
    """滤波 + 起点检测。返回 [(起点, 终点), ...]"""
    w = _sg_window(len(sig), fs)
    s = savgol_filter(np.asarray(sig, float), w, 2)
    # 周期估计：自相关或默认0.8s；用峰间距稳健估计
    thr = np.median(s) + (s.max() - np.median(s)) * 0.5
    peaks, _ = find_peaks(s, height=thr, distance=int(fs * 0.4))
    if len(peaks) < 3:
        return []
    gaps = np.diff(peaks)
    cyc = int(np.median(gaps))
    # 起点 = 每个主峰前下降段的最低谷
    onsets = []
    for p in peaks:
        a = max(0, p - int(cyc * 0.75))
        seg = s[a:p]
        onsets.append(a + int(np.argmin(seg)))
    onsets = sorted(set(onsets))
    return [(a, b) for a, b in zip(onsets[:-1], onsets[1:])
            if int(fs * 0.5) <= b - a <= int(fs * 1.5)]

def normalize_cycle(c):
    """单周期: 滤波→线性基线校正→min-max归一化"""
    w = _sg_window(len(c), fs=len(c) * 2)  # 窗≈12%周期
    s = savgol_filter(np.asarray(c, float), min(w, len(c) - 1 if (len(c) - 1) % 2 == 1 else len(c) - 2), 2)
    s = s - np.linspace(s[0], s[-1], len(s))
    lo, hi = s.min(), s.max()
    return (s - lo) / (hi - lo) if hi - lo > 1e-9 else None

def detect_points(sig_n):
    """五特征点(归一化周期内): [S,P1,T,D,W]；失败返回None"""
    n = len(sig_n)
    S = int(np.argmax(sig_n[: int(n * 0.45)]))
    if sig_n[S] < 0.5:
        return None
    lo, hi = int(n * 0.28), int(n * 0.50)
    pk, _ = find_peaks(-sig_n[lo:hi], prominence=0.04)
    D = next((lo + k for k in pk if sig_n[lo + k] < 0.75), lo + int(np.argmin(sig_n[lo:hi])))
    hw = min(D + int(n * 0.28), n - 2)
    seg = sig_n[D + 2:hw]
    if len(seg) < 3:
        return None
    pk2, _ = find_peaks(seg, prominence=0.02)
    W = D + 2 + (int(pk2[0]) if len(pk2) else int(np.argmax(seg)))
    lt, ht = S + max(3, int(n * 0.08)), D - 2
    if ht - lt < 3:
        return None
    segt = sig_n[lt:ht]
    pkt, _ = find_peaks(segt, prominence=0.02)
    T = lt + (int(pkt[0]) if len(pkt) else int(np.argmax(segt)))
    l1, h1b = S + 2, T - 1
    P1 = (l1 + int(np.argmin(sig_n[l1:h1b])) if h1b - l1 >= 2 else S + max(2, int(n * 0.06)))
    pts = [S, P1, T, D, W]
    return pts if S < P1 < T < D < W else None

def cycle_params(sig_n, pts, fs):
    n = len(sig_n)
    S, P1, T, D, W = pts
    h1 = sig_n[S]
    half = h1 / 2
    w = next((k for k in range(S, n) if sig_n[k] < half), 0)
    return dict(
        HR_bpm=60 * fs / n,
        h2_h1=sig_n[P1] / h1, h3_h1=sig_n[T] / h1,
        h4_h1=sig_n[D] / h1, h5_h1=sig_n[W] / h1,
        dicrotic_amp=sig_n[W] - sig_n[D],
        w_t=(w / n) if w else np.nan,
        t1_t=S / n, t4_t=D / n,
    )

def analyze_signal(sig, fs=1000, min_cycles=3):
    """主入口: 原始信号 → 受试者级参数(周期均值) + 周期级表"""
    cycles = segment_cycles(sig, fs)
    rows = []
    for a, b in cycles:
        c = normalize_cycle(sig[a:b])
        if c is None:
            continue
        pts = detect_points(c)
        if pts is None:
            continue
        rows.append(cycle_params(c, pts, fs) | dict(start=a, end=b))
    cyc_df = pd.DataFrame(rows)
    if len(cyc_df) < min_cycles:
        return dict(ok=False, n_cycles=len(cyc_df), subject=None, cycles=None)
    subj = cyc_df.drop(columns=["start", "end"]).mean().round(4).to_dict()
    return dict(ok=True, n_cycles=len(cyc_df), subject=subj, cycles=cyc_df)

def plot_cycles(sig, fs=1000, n=4):
    import matplotlib.pyplot as plt
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
    cycles = segment_cycles(sig, fs)[:n]
    fig, axes = plt.subplots(1, len(cycles), figsize=(4 * len(cycles), 3.2))
    if len(cycles) == 1:
        axes = [axes]
    for ax, (a, b) in zip(axes, cycles):
        c = normalize_cycle(sig[a:b])
        if c is None:
            continue
        ax.plot(c, lw=1.5)
        pts = detect_points(c)
        if pts:
            for p, lb in zip(pts, ["S", "P1", "T", "D", "W"]):
                ax.plot(p, c[p], "ro", ms=7)
                ax.annotate(lb, (p, c[p]), xytext=(4, 6), textcoords="offset points", color="r")
        ax.set_title(f"周期 {a}-{b}")
    plt.tight_layout()
    plt.savefig("关键点检测_可视化.png", dpi=150)
    plt.close()
    return "关键点检测_可视化.png 已保存"

if __name__ == "__main__":
    # 自检：用开源数据集的真实原始信号演示
    import json
    raw = json.load(open("../第一部分/28239251/Original_DataSet.json", encoding="utf-8"))
    sig = raw[0]["signal"]          # 2001点原始信号
    fs = 190                        # 开源数据有效采样率(锚定)
    res = analyze_signal(sig, fs=fs)
    print(f"受试者 {raw[0]['signal_id']}: 检出 {res['n_cycles']} 个有效周期")
    print(pd.Series(res["subject"]).to_string())
    print(plot_cycles(sig, fs=fs, n=4))
