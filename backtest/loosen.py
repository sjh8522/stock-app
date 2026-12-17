"""매수 조건 완화안 검증 (전 종목 10년, 매도·손절 규칙은 앱과 동일: 중심선 복귀 / 손절 -10% / 60일)"""
import json, sys, time
from concurrent.futures import ThreadPoolExecutor, ProcessPoolExecutor
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent))
import backtest as bt

VAR = {}  # key -> (env pct, bb sigma, second-bottom?)
for pct in (8, 7, 6, 5):
    for sig in (2.0, 1.5):
        for dbl in (True, False):
            VAR[f"e{pct}_b{sig}_{'2nd' if dbl else '1st'}"] = (pct / 100, sig, dbl)

def analyze(args):
    code, name, d = args
    if d is None or len(d) < 400: return {}
    o, c, v = d["Open"].to_numpy(float), d["Close"].to_numpy(float), d["Volume"].to_numpy(float)
    years = d.index.year.to_numpy()
    start = int(np.searchsorted(d.index.values, np.datetime64(bt.START_TRADE)))
    if start >= len(c) - 30: return {}
    ok = (bt.sma(c * v, 20) >= bt.MIN_VALUE) & (c >= bt.MIN_PRICE)
    m13, ma20 = bt.sma(c, 13), bt.sma(c, 20)
    sd = pd.Series(c).rolling(20).std().to_numpy()
    prevc = np.concatenate([[np.nan], c[:-1]])
    ex = c >= np.nan_to_num(m13, nan=1e18)
    out = {}
    for k, (pct, sig, dbl) in VAR.items():
        with np.errstate(invalid="ignore"):
            eb = (c <= m13 * (1 - pct)) & (c <= ma20 - sig * sd)
            prev = np.concatenate([[False], eb[:-1]])
            b = prev & (c > prevc) & (c > o)
            if dbl:
                earlier = (pd.Series(eb.astype(float)).shift(3).rolling(28).sum() >= 1).to_numpy()
                b = b & earlier
        out[k] = bt.simulate(o, c, b, ex, ok, years, start, max_hold=60, stop_pct=0.10)
    return out

def main():
    with ThreadPoolExecutor(8) as ex:
        data = list(ex.map(bt.download, bt.universe()))
    allt = {}
    with ProcessPoolExecutor() as ex:
        for res in ex.map(analyze, data, chunksize=20):
            for k, v in res.items(): allt.setdefault(k, []).extend(v)
    res = {k: bt.stats(v) for k, v in allt.items() if v}
    days = 2700
    L = ["| 매수선 | 볼린저 | 바닥 | 거래수 | 하루 평균 신호 | 승률 | 평균 | PF | 하위5% | 승률16-20 | 승률21- |", "|" + "---|" * 11]
    for k, s in sorted(res.items(), key=lambda x: (-x[1]['win_rate'])):
        pct, sig, dbl = VAR[k]
        L.append(f"| -{int(pct*100)}% | {sig}σ | {'두 번째' if dbl else '첫 반등 포함'} | {s['trades']:,} | {s['trades']/days:.1f} | {s['win_rate']}% | {s['avg_ret']}% | {s['profit_factor']} | {s['p5']}% | {s['win_2016_2020']}% | {s['win_2021_now']}% |")
    bt.OUT.mkdir(exist_ok=True)
    (bt.OUT / "loosen_report.md").write_text("\n".join(L), encoding="utf-8")
    (bt.OUT / "loosen_summary.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    print("\n".join(L))

if __name__ == "__main__": main()
