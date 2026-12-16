"""
선매수·선매도(지정가) 검증 — 전 종목 10년

내일의 Envelope 선을 오늘 미리 계산:
  S12 = 최근 12일 종가 합.  내일 종가가 P일 때 13일선 = (S12 + P) / 13
  선매수가(파랑선 도달가)  P_buy  = 0.92·S12 / (13 − 0.92)   ← 이 가격까지 내려오면 파랑선 이탈
  선매도가(중심선 도달가)  P_mid  = S12 / 12
  선매도가(보라선 도달가)  P_up   = 1.08·S12 / (13 − 1.08)
  볼린저 하단은 오늘 값으로 근사 → 선매수 지정가 = min(P_buy, 오늘 볼린저 하단)

비교 (모두 손절 −10%, 최대 60일):
  bounce      : 종가 이탈 후 다음날 반등(양봉) 확인 → 다음날 시가 매수 (현재 앱)
  limit_close : 지정가 선매수 (장중 저가가 지정가 이하면 체결) → 종가가 중심선 이상이면 다음날 시가 매도
  limit_limit : 지정가 선매수 → 선매도 지정가(내일 중심선 도달가)에 장중 매도
  limit_up    : 지정가 선매수 → 보라선 도달가에 장중 매도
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

NAMES = {
    "bounce": "반등 확인 후 다음날 시가 매수 → 중심선 종가 복귀 매도 (현재 앱)",
    "limit_close": "선매수 지정가 → 중심선 종가 복귀 매도",
    "limit_limit": "선매수 지정가 → 선매도 지정가(중심선 도달가)",
    "limit_up": "선매수 지정가 → 선매도 지정가(보라선 도달가)",
}
STOP = 0.10


def run_limit(o, h, l, c, ok, years, start, buy_px, sell_px=None, exit_close=None):
    n = len(c); out = []; i = start
    while i < n - 2:
        t = i + 1                                  # 오늘(i) 계산한 지정가로 내일(t) 주문
        bp = buy_px[i]
        if not (ok[i] and np.isfinite(bp) and l[t] <= bp):
            i += 1; continue
        px = min(o[t], bp)                         # 시가가 더 낮으면 시가 체결
        j = t; xp = None
        while j < n - 1:
            if sell_px is not None and j > t and np.isfinite(sell_px[j - 1]) and h[j] >= sell_px[j - 1]:
                xp = max(o[j], sell_px[j - 1]); break     # 장중 지정가 매도
            if c[j] <= px * (1 - STOP) or (exit_close is not None and exit_close[j]) or j - t + 1 >= 60:
                xp = o[j + 1]; j += 1; break
            j += 1
        if xp is None:
            xp = c[j]
        r = xp / px - 1 - bt.COST
        if abs(r) < 5:
            out.append((years[t], r, j - t + 1))
        i = j
    return out


def analyze(args):
    code, name, d = args
    if d is None or len(d) < 400:
        return {}
    o, h, l, c, v = (d[k].to_numpy(float) for k in ("Open", "High", "Low", "Close", "Volume"))
    years = d.index.year.to_numpy()
    start = int(np.searchsorted(d.index.values, np.datetime64(bt.START_TRADE)))
    if start >= len(c) - 30:
        return {}
    ok = (bt.sma(c * v, 20) >= bt.MIN_VALUE) & (c >= bt.MIN_PRICE)
    m13, ma20 = bt.sma(c, 13), bt.sma(c, 20)
    sd20 = pd.Series(c).rolling(20).std().to_numpy()
    bbl = ma20 - 2 * sd20
    S12 = pd.Series(c).rolling(12).sum().to_numpy()
    p_buy = np.minimum(0.92 * S12 / (13 - 0.92), bbl)
    p_mid = S12 / 12
    p_up = 1.08 * S12 / (13 - 1.08)
    with np.errstate(invalid="ignore"):
        EB = (c <= m13 * 0.92) & (c <= bbl)
        prev = np.roll(EB, 1); prev[0] = False
        bounce = prev & (c > np.roll(c, 1)) & (c > o)
        ex = c >= np.nan_to_num(m13, nan=1e18)
    res = {"bounce": bt.simulate(o, c, bounce, ex, ok, years, start, max_hold=60, stop_pct=STOP)}
    res["limit_close"] = run_limit(o, h, l, c, ok, years, start, p_buy, exit_close=ex)
    res["limit_limit"] = run_limit(o, h, l, c, ok, years, start, p_buy, sell_px=p_mid, exit_close=None)
    res["limit_up"] = run_limit(o, h, l, c, ok, years, start, p_buy, sell_px=p_up, exit_close=None)
    return res


def main():
    t0 = time.time()
    data = bt.demo_data() if "--demo" in sys.argv else None
    if data is None:
        with ThreadPoolExecutor(8) as ex:
            data = list(ex.map(bt.download, bt.universe()))
    print(f"데이터 {sum(d is not None for _,_,d in data)}종목 ({time.time()-t0:.0f}s)", flush=True)
    allt = {}
    with ProcessPoolExecutor() as ex:
        for res in ex.map(analyze, data, chunksize=20):
            for k, v in res.items():
                allt.setdefault(k, []).extend(v)
    res = {k: bt.stats(v) for k, v in allt.items() if v}
    demo = "--demo" in sys.argv
    bt.OUT.mkdir(exist_ok=True)
    (bt.OUT / ("limit_demo.json" if demo else "limit_summary.json")).write_text(json.dumps({"names": NAMES, "results": res}, ensure_ascii=False, indent=1), encoding="utf-8")
    lines = ["| 방식 | 거래수 | 승률 | 평균 | 평균이익 | 평균손실 | PF | 하위5% | 보유일 | 승률16-20 | 승률21- |", "|" + "---|" * 11]
    for k, s in sorted(res.items(), key=lambda x: -x[1]["win_rate"]):
        lines.append(f"| {NAMES[k]} | {s['trades']:,} | {s['win_rate']}% | {s['avg_ret']}% | {s['avg_win']}% | {s['avg_loss']}% | {s['profit_factor']} | {s['p5']}% | {s['avg_hold']} | {s['win_2016_2020']}% | {s['win_2021_now']}% |")
    (bt.OUT / ("limit_demo.md" if demo else "limit_report.md")).write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
