"""Envelope 13·−8% (기존·수익 우선) 과 10·−10% (신호 우선) 를 같은 종목 차트에서 비교한 그림"""
import sys
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
import FinanceDataReader as fdr

for f in fm.findSystemFonts():
    if "NanumGothic" in f: fm.fontManager.addfont(f)
plt.rcParams["font.family"] = "NanumGothic"; plt.rcParams["axes.unicode_minus"] = False
OUT = Path(__file__).resolve().parent.parent / "results"
CANDS = [("086520", "에코프로"), ("247540", "에코프로비엠"), ("068270", "셀트리온"), ("035720", "카카오"), ("373220", "LG에너지솔루션"),
         ("005930", "삼성전자"), ("000660", "SK하이닉스"), ("028300", "HLB"), ("196170", "알테오젠"), ("042700", "한미반도체"), ("035420", "NAVER"), ("003670", "포스코퓨처엠")]
DAYS = 250


def signals(d, n, dn, sec, exit_mid):
    o, c = d["Open"].to_numpy(float), d["Close"].to_numpy(float)
    m = pd.Series(c).rolling(n).mean().to_numpy(); ma = pd.Series(c).rolling(20).mean().to_numpy(); sd = pd.Series(c).rolling(20).std().to_numpy()
    lo, up = m * (1 - dn), m * 1.08
    with np.errstate(invalid="ignore"):
        eb = (c <= lo) & (c <= ma - 2 * sd)
        prev = np.concatenate([[np.nan], c[:-1]])
        ent = np.concatenate([[False], eb[:-1]]) & (c > prev) & (c > o)
        if sec: ent &= (pd.Series(eb.astype(float)).shift(3).rolling(28).sum() >= 1).to_numpy()
        ex = c >= (m if exit_mid else up)
    buys, sells, i, N, start = [], [], 0, len(c), len(c) - DAYS
    while i < N - 1:
        if not ent[i]: i += 1; continue
        e = i + 1; px = o[e]; j = e
        while j < N and not (ex[j] or c[j] <= px * 0.9 or j - e + 1 >= 60): j += 1
        if i >= start: buys.append(i)
        if j < N and j >= start: sells.append(j)
        i = j + 1
    return m, lo, up, buys, sells


def main():
    best = None
    for code, name in CANDS:
        try:
            d = fdr.DataReader(code, "2024-01-01")[["Open", "High", "Low", "Close", "Volume"]].dropna()
        except Exception: continue
        if len(d) < DAYS + 60: continue
        a = signals(d, 13, 0.08, True, True); b = signals(d, 10, 0.10, False, True)
        score = min(len(a[3]), 3) + min(len(b[3]), 4) + (len(b[3]) > len(a[3]))
        if best is None or score > best[0]: best = (score, code, name, d)
    _, code, name, d = best
    d = d.iloc[-(DAYS + 60):]
    sets = [("기존 · 수익 우선 — Envelope 13일 · ±8%  (두 번째 바닥 반등만 매수)", 13, 0.08, True),
            ("신호 우선 — Envelope 10일 · −10%  (첫 반등도 매수)", 10, 0.10, False)]
    fig, axes = plt.subplots(2, 1, figsize=(10, 11), dpi=130, sharex=True, facecolor="#111317")
    x = np.arange(DAYS); D = d.iloc[-DAYS:]
    for ax, (title, n, dn, sec) in zip(axes, sets):
        m, lo, up, buys, sells = signals(d, n, dn, sec, True)
        off = len(d) - DAYS; o, h, l, c = (D[k].to_numpy(float) for k in ("Open", "High", "Low", "Close"))
        ax.set_facecolor("#111317")
        col = np.where(c >= o, "#f04452", "#3182f6")
        ax.vlines(x, l, h, color=col, linewidth=0.7)
        ax.bar(x, np.abs(c - o) + 1e-9, bottom=np.minimum(o, c), color=col, width=0.7)
        ax.plot(x, up[off:], color="#3182f6", lw=1.6, label=f"파랑선 (+8%)")
        ax.plot(x, m[off:], color="#c9ced8", lw=3); ax.plot(x, m[off:], color="#000000", lw=1.6, label=f"검정선 ({n}일선) = 매도")
        ax.plot(x, lo[off:], color="#f04452", lw=1.6, label=f"빨강선 (−{int(dn*100)}%)")
        for b in buys:
            k = b - off; ax.annotate("매수", (k, l[k]), xytext=(k, l[k] * 0.93), color="#ff6b78", ha="center", fontsize=10, fontweight="bold",
                                     arrowprops=dict(arrowstyle="-|>", color="#ff6b78"))
        for s_ in sells:
            k = s_ - off; ax.annotate("매도", (k, h[k]), xytext=(k, h[k] * 1.07), color="#7fb0ff", ha="center", fontsize=10, fontweight="bold",
                                      arrowprops=dict(arrowstyle="-|>", color="#7fb0ff"))
        ax.set_title(f"{title}\n최근 1년 매수 신호 {len(buys)}번", color="white", fontsize=12, loc="left")
        ax.tick_params(colors="#9aa0ab"); [sp.set_color("#2a2e37") for sp in ax.spines.values()]
        ax.grid(color="#1f232b"); ax.legend(loc="upper left", facecolor="#1a1d23", edgecolor="#2a2e37", labelcolor="white", fontsize=9)
    ticks = list(range(0, DAYS, 40))
    axes[1].set_xticks(ticks); axes[1].set_xticklabels([D.index[t].strftime("%y.%m") for t in ticks])
    fig.suptitle(f"{name} ({code}) 일봉 — Envelope 설정 비교", color="white", fontsize=15, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    OUT.mkdir(exist_ok=True); fig.savefig(OUT / "envchart_compare.png", facecolor=fig.get_facecolor())
    print(name, code)


if __name__ == "__main__": main()
