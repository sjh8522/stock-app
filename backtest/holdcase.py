"""지금 서진시스템과 같은 상태 (Envelope14 하단 근처 · 하락추세(60일선 아래·하락·MACD<0) · RSI 33~43 · 60일 고점 −30%↓ · 코스피 20일 +5%↑)
그 뒤 5·10·20·60일 수익률과 '−10% 먼저 vs +10% 먼저', 그리고 보유 대처법별 결과 (전 종목 10년)"""
import sys, json
from concurrent.futures import ThreadPoolExecutor, ProcessPoolExecutor
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent))
import backtest as bt
from optimize import rsi
MR = None
def ema(x, n): return pd.Series(x).ewm(span=n, adjust=False).mean().to_numpy()
def analyze(args):
    global MR
    code, name, d = args
    if d is None or len(d) < 400: return []
    if MR is None:
        try: MR = json.load(open(bt.OUT / "_kospi.json"))
        except Exception: MR = {}
    o, h, l, c, v = (d[k].to_numpy(float) for k in ("Open", "High", "Low", "Close", "Volume"))
    n = len(c); start = int(np.searchsorted(d.index.values, np.datetime64(bt.START_TRADE)))
    ok = (bt.sma(c * v, 20) >= bt.MIN_VALUE) & (c >= bt.MIN_PRICE)
    m14 = bt.sma(c, 14); lo = m14 * .92; ma60 = bt.sma(c, 60); r = rsi(c, 14)
    macd = ema(c, 12) - ema(c, 26); hi60 = pd.Series(h).rolling(60, min_periods=1).max().to_numpy()
    ma20 = bt.sma(c, 20); sd = pd.Series(c).rolling(20).std().to_numpy(); bbl = ma20 - 2 * sd
    mr = np.array([(MR.get(x) or [None, None, np.nan])[2] if MR.get(x) else np.nan for x in d.index.strftime("%Y%m%d")], float)
    ma60p = np.concatenate([[np.nan] * 5, ma60[:-5]])
    with np.errstate(invalid="ignore"):
        E = ok & (np.abs(c / lo - 1) <= .015) & (c < ma60) & (ma60 < ma60p) & (macd < 0) & (r >= 33) & (r <= 43) & (c <= hi60 * .70) & (mr >= .05)
    out = []; last = -99
    for i in np.flatnonzero(E):
        if i < start or i - last < 10 or i + 61 >= n: continue
        last = i; p = c[i]
        f = lambda k: c[i + k] / p - 1
        up = np.flatnonzero(h[i+1:i+61] >= p * 1.10); dn = np.flatnonzero(l[i+1:i+61] <= p * 0.90)
        first = "up" if len(up) and (not len(dn) or up[0] < dn[0]) else "dn" if len(dn) else "none"
        mn = l[i+1:i+61].min() / p - 1
        # 대처법: A 그냥 20일 보유 · B 볼린저 하단 이탈 후 양봉 반등까지 보유하다 매수선(14중심) 도달 시 매도, 손절 −10% · C 반등(+4%) 오면 절반 매도
        j = i + 1; Bret = None
        while j < min(n - 1, i + 60):
            if c[j] <= p * .90: Bret = o[j + 1] / p - 1; break
            if c[j] >= m14[j]: Bret = o[j + 1] / p - 1; break
            j += 1
        if Bret is None: Bret = c[min(n - 1, i + 60)] / p - 1
        out.append((int(d.index[i].year), f(5), f(10), f(20), f(60), first, mn, Bret))
    return out
def main():
    with ThreadPoolExecutor(8) as ex: data = list(ex.map(bt.download, bt.universe()))
    rows = []
    with ProcessPoolExecutor() as ex:
        for res in ex.map(analyze, data, chunksize=20): rows.extend(res)
    a = np.array([r[1:5] for r in rows]); fs = [r[5] for r in rows]; mn = np.array([r[6] for r in rows]); B = np.array([r[7] for r in rows])
    L = [f"표본 {len(rows)}건", "| 기간 | 오른 비율 | 중간값 | 평균 | 하위 25% | 상위 25% |", "|---|---|---|---|---|---|"]
    for k, nm in enumerate(["5일 뒤", "10일 뒤", "20일 뒤", "60일 뒤"]):
        x = a[:, k]; L.append(f"| {nm} | {(x>0).mean()*100:.1f}% | {np.median(x)*100:.1f}% | {x.mean()*100:.1f}% | {np.percentile(x,25)*100:.1f}% | {np.percentile(x,75)*100:.1f}% |")
    L.append(f"\n60일 안에 +10% 먼저: {fs.count('up')/len(fs)*100:.1f}% · −10% 먼저: {fs.count('dn')/len(fs)*100:.1f}% · 둘 다 없음: {fs.count('none')/len(fs)*100:.1f}%")
    L.append(f"60일 안 최저점 중간값: {np.median(mn)*100:.1f}% · −20% 이상 더 빠진 비율: {(mn<=-.2).mean()*100:.1f}%")
    L.append(f"대처 B (중심선 오면 매도, −10% 손절): 수익 {(B>0).mean()*100:.1f}% · 평균 {B.mean()*100:.1f}% · 중간값 {np.median(B)*100:.1f}%")
    yr = {}
    for r in rows: yr.setdefault(r[0], []).append(r[3])
    L.append("연도별 20일 뒤 오른 비율: " + ", ".join(f"{y} {np.mean(np.array(v)>0)*100:.0f}%({len(v)})" for y, v in sorted(yr.items())))
    bt.OUT.mkdir(exist_ok=True); (bt.OUT / "holdcase_report.md").write_text("\n".join(L), encoding="utf-8"); print("\n".join(L))
if __name__ == "__main__": main()
