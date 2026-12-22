"""Envelope 13일 vs 14일 (±8%) · RSI(14) 40 이하 조건 추가 효과 (전 종목 10년, 학습/검증 분리)"""
import json, sys, itertools
from concurrent.futures import ThreadPoolExecutor, ProcessPoolExecutor
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent))
import backtest as bt
from optimize import fsim, rsi, st

def analyze(args):
    code, name, d = args
    if d is None or len(d) < 400: return {}
    o, h, c, v = (d[k].to_numpy(float) for k in ("Open", "High", "Close", "Volume"))
    years = d.index.year.to_numpy(); n = len(c)
    start = int(np.searchsorted(d.index.values, np.datetime64(bt.START_TRADE)))
    if start >= n - 30: return {}
    ok = (bt.sma(c * v, 20) >= bt.MIN_VALUE) & (c >= bt.MIN_PRICE)
    ma20 = bt.sma(c, 20); sd = pd.Series(c).rolling(20).std().to_numpy(); prev = np.concatenate([[np.nan], c[:-1]])
    r = rsi(c, 14); sh = lambda x: np.concatenate([[False], x[:-1]])
    out = {}
    with np.errstate(invalid="ignore"):
        for nn in (13, 14):
            m = bt.sma(c, nn); eb = (c <= m * 0.92) & (c <= ma20 - 2 * sd)
            b = sh(eb) & (c > prev) & (c > o); sec = (pd.Series(eb.astype(float)).shift(3).rolling(28).sum() >= 1).to_numpy()
            Xm = c >= np.nan_to_num(m, nan=1e18); Xu = c >= np.nan_to_num(m * 1.08, nan=1e18)
            for rk, rm in (("RSI 조건 없음", np.ones(n, bool)), ("이탈일 RSI≤40", sh(r <= 40)), ("이탈일 RSI≤30", sh(r <= 30)), ("반등일 RSI≤40", r <= 40)):
                for xk, X in (("검정선 매도", Xm), ("파랑선 매도", Xu)):
                    out[f"{nn}일 · {rk} · {xk}"] = fsim(o, c, b & sec & rm, ok, years, start, X)
            # RSI 70 이상 매도 (검정선 도달 전이라도)
            out[f"{nn}일 · 이탈일 RSI≤40 · 검정선 또는 RSI≥70 매도"] = fsim(o, c, b & sec & sh(r <= 40), ok, years, start, Xm | (r >= 70))
            out[f"{nn}일 · 이탈일 RSI≤40 · RSI≥70 매도만"] = fsim(o, c, b & sec & sh(r <= 40), ok, years, start, r >= 70)
    return out

def main():
    with ThreadPoolExecutor(8) as ex: data = list(ex.map(bt.download, bt.universe()))
    allt = {}
    with ProcessPoolExecutor() as ex:
        for res in ex.map(analyze, data, chunksize=20):
            for k, v in res.items(): allt.setdefault(k, []).extend(v)
    res = {k: st(v) for k, v in allt.items() if v}
    L = ["| 조건 | 하루 신호 | 승률 | 평균 | PF | 보유일 | 검증 21~ 승률/평균/PF | 최악해 |", "|" + "---|" * 8]
    for k, s in res.items():
        a, e = s["all"], s["test"] or {}
        L.append(f"| {k} | {a['n']/2700:.1f} | {a['win']}% | {a['avg']}% | {a['pf']} | {a['hold']} | {e.get('win','-')}% / {e.get('avg','-')}% / PF {e.get('pf','-')} | {s['worst']}% |")
    bt.OUT.mkdir(exist_ok=True); (bt.OUT / "env14_report.md").write_text("\n".join(L), encoding="utf-8"); print("\n".join(L))

if __name__ == "__main__": main()
