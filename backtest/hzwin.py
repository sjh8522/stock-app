"""중기(주봉)·장기(월봉) 신호 승률 — 앱과 같은 규칙: Envelope 14·±8% + 볼린저(20,2) 하단 동시 이탈 → 두 번째 바닥 양봉 반등 → 다음 봉 시가 매수
매도: 파랑선(+8%) 도달 / 손절 −10% / 최대 60봉 (전 종목 10년 일봉 → 주봉·월봉으로 묶음)"""
import sys
from concurrent.futures import ThreadPoolExecutor, ProcessPoolExecutor
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent))
import backtest as bt
from optimize import fsim, st

def analyze(args):
    code, name, d = args
    if d is None or len(d) < 400: return {}
    out = {}
    for rule, key in (("W-FRI", "중기 주봉"), ("ME", "장기 월봉")):
        r = d.resample(rule).agg({"Open": "first", "High": "max", "Low": "min", "Close": "last", "Volume": "sum"}).dropna()
        if len(r) < 40: continue
        o, c, v = r["Open"].to_numpy(float), r["Close"].to_numpy(float), r["Volume"].to_numpy(float)
        years = r.index.year.to_numpy(); start = int(np.searchsorted(r.index.values, np.datetime64(bt.START_TRADE)))
        ok = c * v / (5 if rule.startswith("W") else 21) >= bt.MIN_VALUE   # 하루 평균 거래대금 5억 이상
        m = bt.sma(c, 14); ma = bt.sma(c, 20); sd = pd.Series(c).rolling(20).std().to_numpy(); prev = np.concatenate([[np.nan], c[:-1]])
        with np.errstate(invalid="ignore"):
            eb = (c <= m * 0.92) & (c <= ma - 2 * sd)
            ent = np.concatenate([[False], eb[:-1]]) & (c > prev) & (c > o) & (pd.Series(eb.astype(float)).shift(3).rolling(28).sum() >= 1).to_numpy()
            ent1 = np.concatenate([[False], eb[:-1]]) & (c > prev) & (c > o)
            out[key + "|두 번째 바닥 · 파랑선"] = fsim(o, c, ent, ok, years, start, c >= np.nan_to_num(m * 1.08, nan=1e18))
            out[key + "|두 번째 바닥 · 검정선"] = fsim(o, c, ent, ok, years, start, c >= np.nan_to_num(m, nan=1e18))
            out[key + "|첫 반등 포함 · 파랑선"] = fsim(o, c, ent1, ok, years, start, c >= np.nan_to_num(m * 1.08, nan=1e18))
            out[key + "|첫 반등 포함 · 검정선"] = fsim(o, c, ent1, ok, years, start, c >= np.nan_to_num(m, nan=1e18))
    return out

def main():
    bt.START_DATA = "2010-01-01"
    with ThreadPoolExecutor(8) as ex: data = list(ex.map(bt.download, bt.universe()))
    allt = {}
    with ProcessPoolExecutor() as ex:
        for res in ex.map(analyze, data, chunksize=20):
            for k, v in res.items(): allt.setdefault(k, []).extend(v)
    res = {k: st(v) for k, v in allt.items() if v}
    L = ["| 기준 | 규칙 | 거래 | 승률 | 거래당 | PF | 보유(봉) | 검증 21~ 승률/거래당 |", "|" + "---|" * 8]
    for k, s in res.items():
        a, e = s["all"], s["test"] or {}
        L.append(f"| {k.split('|')[0]} | {k.split('|')[1]} | {a['n']:,} | {a['win']}% | {a['avg']}% | {a['pf']} | {a['hold']} | {e.get('win','-')}% / {e.get('avg','-')}% |")
    bt.OUT.mkdir(exist_ok=True); (bt.OUT / "hzwin_report.md").write_text("\n".join(L), encoding="utf-8"); print("\n".join(L))

if __name__ == "__main__": main()
