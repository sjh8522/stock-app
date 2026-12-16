"""
Envelope 하한 + 볼린저 하단 매수 전략에 '하락추세 제외' / '반등 확인' / '위쪽 미체결 갭' 필터를 붙였을 때
승률이 오르는지 전 종목으로 검증 + 갭이 실제로 얼마나 메워지는지 통계.
매도: Envelope 중심선 복귀 / 손절 -10% / 60거래일 (앱과 동일)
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

FILTERS = {
    "base":        "필터 없음 (현재 앱)",
    "up200":       "200일선 위",
    "ma60up":      "60일선 상승 중",
    "ma120up":     "120일선 상승 중",
    "notlow":      "52주 최저가보다 15% 이상 위",
    "nolow20":     "최근 20일 신저가 아님",
    "bounce":      "반등 확인 (신호 다음날 양봉+전일보다 상승)",
    "bounce120":   "반등 확인 + 120일선 상승",
    "bounce_nl":   "반등 확인 + 52주 최저가 15% 위",
    "gap":         "위쪽에 미체결 하락갭 있음 (15% 이내)",
    "bounce_gap":  "반등 확인 + 위쪽 미체결 갭",
}
GAP_MIN = 0.02      # 갭 크기 2% 이상
GAP_LOOK = 120      # 최근 120거래일 안의 갭


def gaps_above(h, l, c):
    """각 날짜 t에 대해: t 이전 120일 안에 생긴 하락갭(전일 저가 > 당일 고가) 중 아직 안 메워졌고
    현재가 위 15% 이내에 갭 하단이 있으면 True"""
    n = len(c)
    out = np.zeros(n, bool)
    events = [k for k in range(1, n) if h[k] < l[k - 1] * (1 - GAP_MIN) + 1e-9 and (l[k - 1] - h[k]) / l[k - 1] >= GAP_MIN]
    for k in events:
        top = l[k - 1]; bottom = h[k]
        run_hi = np.maximum.accumulate(h[k:])
        filled = np.where(run_hi >= top)[0]
        end = k + (filled[0] if len(filled) else n - k)
        for t in range(k + 1, min(end, k + GAP_LOOK, n)):
            if bottom <= c[t] * 1.15 and bottom > c[t]:
                out[t] = True
    return out, events


def gap_fill_stats(h, l, c, ok, start):
    """하락갭: 이후 위로 메워짐(전일 저가 도달) / 상승갭: 이후 아래로 메워짐(전일 고가 도달)"""
    res = []
    n = len(c)
    for k in range(max(1, start), n - 61):
        if not ok[k]:
            continue
        if (l[k - 1] - h[k]) / l[k - 1] >= GAP_MIN:            # 하락갭
            top = l[k - 1]; fut = np.maximum.accumulate(h[k + 1:k + 61])
            res.append(("down", bool((fut[:5] >= top).any()), bool((fut[:20] >= top).any()), bool((fut >= top).any())))
        elif (l[k] - h[k - 1]) / h[k - 1] >= GAP_MIN:          # 상승갭
            bot = h[k - 1]; fut = np.minimum.accumulate(l[k + 1:k + 61])
            res.append(("up", bool((fut[:5] <= bot).any()), bool((fut[:20] <= bot).any()), bool((fut <= bot).any())))
    return res


def analyze(args):
    code, name, d = args
    if d is None or len(d) < 400:
        return {}, []
    o, h, l, c, v = (d[k].to_numpy(float) for k in ("Open", "High", "Low", "Close", "Volume"))
    years = d.index.year.to_numpy()
    start = int(np.searchsorted(d.index.values, np.datetime64(bt.START_TRADE)))
    if start >= len(c) - 30:
        return {}, []
    ok = (bt.sma(c * v, 20) >= bt.MIN_VALUE) & (c >= bt.MIN_PRICE)
    m13, ma20, ma60, ma120, ma200 = bt.sma(c, 13), bt.sma(c, 20), bt.sma(c, 60), bt.sma(c, 120), bt.sma(c, 200)
    sd20 = pd.Series(c).rolling(20).std().to_numpy()
    lo252 = pd.Series(c).rolling(252).min().to_numpy()
    lo20prev = pd.Series(c).rolling(20).min().shift(1).to_numpy()
    with np.errstate(invalid="ignore"):
        EB = (c <= m13 * 0.92) & (c <= ma20 - 2 * sd20)
        prevEB = np.roll(EB, 1); prevEB[0] = False
        bounce = prevEB & (c > np.roll(c, 1)) & (c > o)
        up200 = c > ma200
        ma60up = ma60 > np.roll(ma60, 5)
        ma120up = ma120 > np.roll(ma120, 5)
        notlow = c > lo252 * 1.15
        nolow20 = c > lo20prev
        ex = c >= np.nan_to_num(m13, nan=1e18)
    gap, _ = gaps_above(h, l, c)
    sigs = {"base": EB, "up200": EB & up200, "ma60up": EB & ma60up, "ma120up": EB & ma120up, "notlow": EB & notlow,
            "nolow20": EB & nolow20, "bounce": bounce, "bounce120": bounce & ma120up, "bounce_nl": bounce & notlow,
            "gap": EB & gap, "bounce_gap": bounce & gap}
    out = {k: bt.simulate(o, c, s, ex, ok, years, start, max_hold=60, stop_pct=0.10) for k, s in sigs.items()}
    return out, gap_fill_stats(h, l, c, ok, start)


def main():
    t0 = time.time()
    if "--demo" in sys.argv:
        data = bt.demo_data()
    else:
        with ThreadPoolExecutor(8) as ex:
            data = list(ex.map(bt.download, bt.universe()))
    print(f"데이터 {sum(d is not None for _,_,d in data)}종목 ({time.time()-t0:.0f}s)", flush=True)
    allt, gstats = {}, []
    with ProcessPoolExecutor() as ex:
        for res, gs in ex.map(analyze, data, chunksize=20):
            for k, v in res.items():
                allt.setdefault(k, []).extend(v)
            gstats.extend(gs)
    res = {k: bt.stats(v) for k, v in allt.items() if v}
    g = pd.DataFrame(gstats, columns=["kind", "d5", "d20", "d60"])
    gap = {kind: {"count": int(len(x)), "fill_5d": round(x.d5.mean() * 100, 1), "fill_20d": round(x.d20.mean() * 100, 1),
                  "fill_60d": round(x.d60.mean() * 100, 1)} for kind, x in g.groupby("kind")} if len(g) else {}
    demo = "--demo" in sys.argv
    bt.OUT.mkdir(exist_ok=True)
    (bt.OUT / ("filters_demo.json" if demo else "filters_summary.json")).write_text(
        json.dumps({"filters": FILTERS, "results": res, "gap_fill": gap}, ensure_ascii=False, indent=1), encoding="utf-8")
    lines = ["| 필터 | 거래수 | 연간 | 승률 | 평균 | 평균이익 | 평균손실 | PF | 하위5% | 승률16-20 | 승률21- |", "|" + "---|" * 11]
    for k, s in sorted(res.items(), key=lambda x: -x[1]["win_rate"]):
        lines.append(f"| {FILTERS[k]} | {s['trades']:,} | {round(s['trades']/11):,} | {s['win_rate']}% | {s['avg_ret']}% | {s['avg_win']}% | {s['avg_loss']}% | {s['profit_factor']} | {s['p5']}% | {s['win_2016_2020']}% | {s['win_2021_now']}% |")
    lines += ["", "갭 메움 확률 (갭 2% 이상, 5/20/60거래일 안에 완전히 메워진 비율):"]
    for kind, x in gap.items():
        lines.append(f"- {'하락갭(위로 메움)' if kind == 'down' else '상승갭(아래로 메움)'}: {x['count']:,}건 · 5일 {x['fill_5d']}% · 20일 {x['fill_20d']}% · 60일 {x['fill_60d']}%")
    (bt.OUT / ("filters_demo.md" if demo else "filters_report.md")).write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
