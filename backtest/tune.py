"""
사용자 지적 사항 검증 (전 종목 10년)
 매수
  base       : 현재 앱 — 매수선·볼린저 하단 이탈 후 반등(양봉) 매수 → 중심선 복귀 / 손절 -10% / 60일
  steep      : base + 20일선이 5일 동안 3% 넘게 급락 중이면 제외 (급락 중 첫 이탈 거르기)
  double     : base + 직전 30일 안에 이미 한 번 이탈했던 경우만 (두 번째 바닥)
  steep_or_d : 급락 중이 아니거나, 급락 중이라도 두 번째 바닥이면 매수
  pullback   : 새 규칙 — 상승추세(20>60일선, 60일선 상승, 종가>60일선)에서 저가가 20일선에 닿은 다음날
               양봉+전일보다 상승이면 매수 → 매도선(보라) 도달 또는 60일선 이탈 / 손절 -10% / 40일
 매도 (고점매도 신호 뒤 5·10·20일 주가 변화 — 많이 떨어질수록 좋은 매도 신호)
  peak_base, peak_noup(정배열 상승추세면 끔), peak_purple(보라선 터치만), peak_purple_noup
"""
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor, ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import backtest as bt

BUY = {"base": "현재 앱 (이탈 후 반등)", "steep": "급락 중 첫 이탈 제외", "double": "두 번째 바닥만",
       "steep_or_d": "급락 중이면 두 번째 바닥만", "pullback": "새 규칙: 상승추세 20일선 눌림목"}
SELL = {"peak_base": "현재 앱 고점매도", "peak_noup": "정배열 상승추세면 끔", "peak_purple": "보라선 터치만",
        "peak_purple_noup": "보라선 터치만 + 상승추세면 끔"}


def peaks(c, o, h, up, bbu, m13, mask):
    hot = (h >= up) | (c >= bbu)
    out, armed = [], True
    for k in range(21, len(c)):
        if armed and hot[max(0, k - 5):k + 1].any() and c[k] < c[k - 1] and c[k] < o[k]:
            if mask[k]:
                out.append(k)
            armed = False
        elif not armed and c[k] < m13[k]:
            armed = True
    return out


def analyze(args):
    code, name, d = args
    if d is None or len(d) < 400:
        return {}, {}
    o, h, l, c, v = (d[k].to_numpy(float) for k in ("Open", "High", "Low", "Close", "Volume"))
    years = d.index.year.to_numpy()
    start = int(np.searchsorted(d.index.values, np.datetime64(bt.START_TRADE)))
    if start >= len(c) - 30:
        return {}, {}
    ok = (bt.sma(c * v, 20) >= bt.MIN_VALUE) & (c >= bt.MIN_PRICE)
    m13, ma5, ma20, ma60 = bt.sma(c, 13), bt.sma(c, 5), bt.sma(c, 20), bt.sma(c, 60)
    sd20 = pd.Series(c).rolling(20).std().to_numpy()
    lo, upb, bbl, bbu = m13 * 0.92, m13 * 1.08, ma20 - 2 * sd20, ma20 + 2 * sd20
    sh = lambda x, n: np.concatenate([np.full(n, np.nan), x[:-n]])
    with np.errstate(invalid="ignore"):
        EB = (c <= lo) & (c <= bbl)
        prev = np.concatenate([[False], EB[:-1]])
        bounce = prev & (c > sh(c, 1)) & (c > o)
        steep = ma20 < sh(ma20, 5) * 0.97
        ebs = pd.Series(EB.astype(float))
        earlier = (ebs.shift(3).rolling(28).sum() >= 1).to_numpy()        # 3~30일 전에 이탈 이력
        ex = c >= np.nan_to_num(m13, nan=1e18)
        uptrend = (ma20 > ma60) & (ma60 > sh(ma60, 5)) & (c > ma60)
        touch = l <= ma20 * 1.01
        pull = np.concatenate([[False], (uptrend & touch)[:-1]]) & uptrend & (c > sh(c, 1)) & (c > o) & ~bounce
        pull_exit = (c >= np.nan_to_num(upb, nan=1e18)) | (c < np.nan_to_num(ma60, nan=-1))
        aligned = (ma5 > ma20) & (ma20 > ma60) & (ma60 > sh(ma60, 5))
    sig = {"base": bounce, "steep": bounce & ~steep, "double": bounce & earlier, "steep_or_d": bounce & (~steep | earlier)}
    res = {k: bt.simulate(o, c, s, ex, ok, years, start, max_hold=60, stop_pct=0.10) for k, s in sig.items()}
    res["pullback"] = bt.simulate(o, c, pull, pull_exit, ok, years, start, max_hold=40, stop_pct=0.10)

    fwd = {}
    allm = np.ones(len(c), bool)
    variants = {"peak_base": (h, allm), "peak_noup": (h, ~aligned), "peak_purple": (h, allm), "peak_purple_noup": (h, ~aligned)}
    for k, (hh, mask) in variants.items():
        bbu_use = bbu if "purple" not in k else np.full(len(c), np.inf)
        idx = peaks(c, o, hh, upb, bbu_use, m13, mask & ok)
        rows = []
        for t in idx:
            if t < start or t + 21 >= len(c):
                continue
            rows.append((c[t + 5] / c[t] - 1, c[t + 10] / c[t] - 1, c[t + 20] / c[t] - 1))
        fwd[k] = rows
    return res, fwd


def main():
    t0 = time.time()
    data = bt.demo_data() if "--demo" in sys.argv else None
    if data is None:
        with ThreadPoolExecutor(8) as ex:
            data = list(ex.map(bt.download, bt.universe()))
    print(f"데이터 {sum(d is not None for _,_,d in data)}종목 ({time.time()-t0:.0f}s)", flush=True)
    allt, allf = {}, {}
    with ProcessPoolExecutor() as ex:
        for res, fwd in ex.map(analyze, data, chunksize=20):
            for k, v in res.items():
                allt.setdefault(k, []).extend(v)
            for k, v in fwd.items():
                allf.setdefault(k, []).extend(v)
    buy = {k: bt.stats(v) for k, v in allt.items() if v}
    sell = {}
    for k, rows in allf.items():
        a = np.array(rows) if rows else np.zeros((0, 3))
        if len(a):
            sell[k] = {"signals": int(len(a)), "per_year": round(len(a) / 11), **{f"avg_{n}d": round(float(a[:, i].mean() * 100), 2) for i, n in enumerate((5, 10, 20))},
                       **{f"fell_{n}d": round(float((a[:, i] < 0).mean() * 100), 1) for i, n in enumerate((5, 10, 20))}}
    demo = "--demo" in sys.argv
    bt.OUT.mkdir(exist_ok=True)
    (bt.OUT / ("tune_demo.json" if demo else "tune_summary.json")).write_text(json.dumps({"buy": buy, "sell": sell}, ensure_ascii=False, indent=1), encoding="utf-8")
    L = ["## 매수 규칙", "| 규칙 | 거래수 | 승률 | 평균 | 평균이익 | 평균손실 | PF | 승률16-20 | 승률21- |", "|" + "---|" * 9]
    for k, s in sorted(buy.items(), key=lambda x: -x[1]["win_rate"]):
        L.append(f"| {BUY[k]} | {s['trades']:,} | {s['win_rate']}% | {s['avg_ret']}% | {s['avg_win']}% | {s['avg_loss']}% | {s['profit_factor']} | {s['win_2016_2020']}% | {s['win_2021_now']}% |")
    L += ["", "## 고점매도 신호 뒤 주가 (하락 비율이 높고 평균이 낮을수록 좋은 매도)", "| 규칙 | 신호수 | 5일 평균 | 10일 평균 | 20일 평균 | 10일 뒤 하락 비율 | 20일 뒤 하락 비율 |", "|" + "---|" * 7]
    for k, s in sell.items():
        L.append(f"| {SELL[k]} | {s['signals']:,} | {s['avg_5d']}% | {s['avg_10d']}% | {s['avg_20d']}% | {s['fell_10d']}% | {s['fell_20d']}% |")
    (bt.OUT / ("tune_demo.md" if demo else "tune_report.md")).write_text("\n".join(L), encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
