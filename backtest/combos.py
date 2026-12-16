"""Envelope·볼린저·RSI(2) 조합 비교 (전 종목). 매도는 모두 Envelope 중심선(13일선) 복귀, 최대 60일."""
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor, ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import backtest as bt

ENTRIES = {
    "E":        "Envelope 하한",
    "E+B":      "Envelope 하한 + 볼린저 하단",
    "E+R":      "Envelope 하한 + RSI(2)<10",
    "E+B+R":    "Envelope + 볼린저 + RSI(2) 모두",
    "E+200":    "Envelope 하한 + 200일선 위",
    "E+R+200":  "Envelope + RSI(2) + 200일선 위",
    "2of3":     "Envelope·볼린저·RSI(2) 중 2개 이상",
}
STOPS = {"no": None, "s10": 0.10, "s15": 0.15}


def analyze(args):
    code, name, d = args
    out = {}
    if d is None or len(d) < 400:
        return out
    o, c, v = d["Open"].to_numpy(float), d["Close"].to_numpy(float), d["Volume"].to_numpy(float)
    years = d.index.year.to_numpy()
    start = int(np.searchsorted(d.index.values, np.datetime64(bt.START_TRADE)))
    if start >= len(c) - 30:
        return out
    ok = (bt.sma(c * v, 20) >= bt.MIN_VALUE) & (c >= bt.MIN_PRICE)
    m13, ma20, ma200 = bt.sma(c, 13), bt.sma(c, 20), bt.sma(c, 200)
    sd20 = pd.Series(c).rolling(20).std().to_numpy()
    r2 = bt.rsi(c, 2)
    with np.errstate(invalid="ignore"):
        E = c <= m13 * 0.92
        B = c <= ma20 - 2 * sd20
        R = r2 < 10
        U = c > ma200
    sigs = {"E": E, "E+B": E & B, "E+R": E & R, "E+B+R": E & B & R, "E+200": E & U,
            "E+R+200": E & R & U, "2of3": (E.astype(int) + B + R) >= 2}
    with np.errstate(invalid="ignore"):
        ex = c >= np.nan_to_num(m13, nan=1e18)
    for ek, sig in sigs.items():
        for sk, sp in STOPS.items():
            out[f"{ek}|{sk}"] = bt.simulate(o, c, sig, ex, ok, years, start, max_hold=60, stop_pct=sp)
    return out


def main():
    t0 = time.time()
    data = bt.demo_data() if "--demo" in sys.argv else None
    if data is None:
        uni = bt.universe()
        with ThreadPoolExecutor(8) as ex:
            data = list(ex.map(bt.download, uni))
    print(f"데이터 {sum(d is not None for _,_,d in data)}종목 ({time.time()-t0:.0f}s)", flush=True)
    allt = {}
    with ProcessPoolExecutor() as ex:
        for res in ex.map(analyze, data, chunksize=20):
            for k, v in res.items():
                allt.setdefault(k, []).extend(v)
    years = 2026 - 2016 + 1
    res = {}
    for k, v in allt.items():
        s = bt.stats(v)
        if s:
            s["trades_per_year"] = round(s["trades"] / years)
            res[k] = s
    bt.OUT.mkdir(exist_ok=True)
    demo = "--demo" in sys.argv
    (bt.OUT / ("combos_demo.json" if demo else "combos_summary.json")).write_text(
        json.dumps({"entries": ENTRIES, "stops": {k: v for k, v in STOPS.items()}, "results": res}, ensure_ascii=False, indent=1), encoding="utf-8")
    lines = ["| 조합 | 손절 | 거래수 | 연간 | 승률 | 평균 | 평균이익 | 평균손실 | PF | 하위5% | 최악 | 승률16-20 | 승률21- |", "|" + "---|" * 13]
    for k, s in sorted(res.items(), key=lambda x: -x[1]["win_rate"]):
        e, st = k.split("|")
        lines.append(f"| {ENTRIES[e]} | {st} | {s['trades']:,} | {s['trades_per_year']:,} | {s['win_rate']}% | {s['avg_ret']}% | {s['avg_win']}% | {s['avg_loss']}% | {s['profit_factor']} | {s['p5']}% | {s['worst']}% | {s['win_2016_2020']}% | {s['win_2021_now']}% |")
    (bt.OUT / ("combos_demo.md" if demo else "combos_report.md")).write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
