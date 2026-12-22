"""Envelope(13, ±8%) 하단(빨강) 매수에 '상승할 수 있는 조건'을 더한 검증 (전 종목 10년, 손절 -10%, 60일)
매수 후보: 종가 ≤ 하단 × 1.01 (하단 근처·이탈)
상승 조건
  now    : 조건 없음 (바로 매수)
  bounce : 다음 날 양봉 + 전일보다 상승 (상승 확인)
  b_nolow: 반등 + 52주 최저가 대비 15% 이상 위 (신저가권 하락 종목 제외)
  b_ma60 : 반등 + 60일선 상승 중 (중기 상승 추세)
  b_ma120: 반등 + 120일선 상승 중
  b_2nd  : 반등 + 두 번째 바닥 (3~30일 전에도 하단 근처·이탈)
  b_2nd_nolow: 두 번째 바닥 반등 + 신저가권 제외
  b_2nd_ma60 : 두 번째 바닥 반등 + 60일선 상승
매도: 상단(파랑) / 중단(13일선) / ½ 중단 + ½ 상단"""
import json, sys
from concurrent.futures import ThreadPoolExecutor, ProcessPoolExecutor
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent))
import backtest as bt
from bbcombo import sim_split

COND = {"now": "바로 매수 (조건 없음)", "bounce": "양봉 반등 확인", "b_nolow": "반등 + 신저가권 제외",
        "b_ma60": "반등 + 60일선 상승", "b_ma120": "반등 + 120일선 상승", "b_2nd": "두 번째 바닥 반등",
        "b_2nd_nolow": "두 번째 바닥 반등 + 신저가권 제외", "b_2nd_ma60": "두 번째 바닥 반등 + 60일선 상승"}
EXIT = {"up": "상단(파랑)", "mid": "중단(13일선)", "split": "½ 중단 + ½ 상단"}


def analyze(args):
    code, name, d = args
    if d is None or len(d) < 400: return {}
    o, c, v = d["Open"].to_numpy(float), d["Close"].to_numpy(float), d["Volume"].to_numpy(float)
    years = d.index.year.to_numpy()
    start = int(np.searchsorted(d.index.values, np.datetime64(bt.START_TRADE)))
    if start >= len(c) - 30: return {}
    ok = (bt.sma(c * v, 20) >= bt.MIN_VALUE) & (c >= bt.MIN_PRICE)
    m13, m60, m120 = bt.sma(c, 13), bt.sma(c, 60), bt.sma(c, 120)
    prevc = np.concatenate([[np.nan], c[:-1]])
    lo252 = pd.Series(c).rolling(252, min_periods=60).min().to_numpy()
    def rising(m): return m > np.concatenate([np.full(5, np.nan), m[:-5]])
    out = {}
    with np.errstate(invalid="ignore"):
        near = c <= np.nan_to_num(m13, nan=-1) * 0.92 * 1.01
        bull = (c > prevc) & (c > o)
        b = np.concatenate([[False], near[:-1]]) & bull
        second = (pd.Series(near.astype(float)).shift(3).rolling(28).sum() >= 1).to_numpy()
        nolow = c > lo252 * 1.15
        ent = {"now": near, "bounce": b, "b_nolow": b & nolow, "b_ma60": b & rising(m60), "b_ma120": b & rising(m120),
               "b_2nd": b & second, "b_2nd_nolow": b & second & nolow, "b_2nd_ma60": b & second & rising(m60)}
        X = {"up": c >= np.nan_to_num(m13, nan=1e18) * 1.08, "mid": c >= np.nan_to_num(m13, nan=1e18)}
        for k, en in ent.items():
            out[f"{k}|up"] = bt.simulate(o, c, en, X["up"], ok, years, start, max_hold=60, stop_pct=0.10)
            out[f"{k}|mid"] = bt.simulate(o, c, en, X["mid"], ok, years, start, max_hold=60, stop_pct=0.10)
            out[f"{k}|split"] = sim_split(o, c, en, X["mid"], X["up"], ok, years, start)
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
    for s in res.values(): s["per_day"] = round(s["avg_ret"] / max(s["avg_hold"], 0.1), 3)
    L = ["| 매수 조건 | 매도 | 거래수 | 하루 신호 | 승률 | 평균 | 중간값 | PF | 보유일 | 하루당 | 최악해 승률 |", "|" + "---|" * 11]
    for k, s in sorted(res.items(), key=lambda x: -x[1]["profit_factor"]):
        ck, xk = k.split("|")
        worst = min(s["by_year"].values()) if s.get("by_year") else 0
        L.append(f"| {COND[ck]} | {EXIT[xk]} | {s['trades']:,} | {s['trades']/days:.1f} | {s['win_rate']}% | {s['avg_ret']}% | {s['median_ret']}% | {s['profit_factor']} | {s['avg_hold']} | {s['per_day']}% | {worst}% |")
    bt.OUT.mkdir(exist_ok=True)
    (bt.OUT / "envtrend_report.md").write_text("\n".join(L), encoding="utf-8")
    (bt.OUT / "envtrend_summary.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__": main()
