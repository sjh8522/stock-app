"""볼린저(20,2) 단순 매매 검증 (전 종목 10년)
매수: 종가가 볼린저 하단 이하 → 다음 날 시가 매수
매도: 종가가 볼린저 상단 이상 (또는 중심선) → 다음 날 시가 매도, 손절 -10%, 최대 60거래일
비교용: 지금까지 쓰던 규칙 (매수선 -7% + 볼린저 하단, 두 번째 바닥 반등, 중심선 매도)"""
import json, sys
from concurrent.futures import ThreadPoolExecutor, ProcessPoolExecutor
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent))
import backtest as bt

VAR = {
    "env_near_to_up": "Envelope(13,±8%) 하단 근처(1%)·이탈 매수 → 상단 매도",
    "env_near_to_mid": "Envelope 하단 근처·이탈 매수 → 중단(13일선) 매도",
    "bb_lo_to_up":      "하단 이탈 매수 → 상단 도달 매도",
    "bb_lo_to_mid":     "하단 이탈 매수 → 중심선(20일선) 매도",
    "bb_lo_to_up_nodown": "하단 이탈 매수 → 상단 매도 (신저가권 제외)",
    "bb_bounce_to_up":  "하단 이탈 후 양봉 반등 매수 → 상단 매도",
    "old_rule":         "기존 규칙 (매수선 -7%·두 번째 바닥 반등 → 중심선)",
}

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
    lo, up = ma20 - 2 * sd, ma20 + 2 * sd
    prevc = np.concatenate([[np.nan], c[:-1]])
    lo252 = pd.Series(c).rolling(252, min_periods=1).min().to_numpy()
    out = {}
    with np.errstate(invalid="ignore"):
        brk = c <= np.nan_to_num(lo, nan=-1)
        ex_up = c >= np.nan_to_num(up, nan=1e18)
        ex_mid = c >= np.nan_to_num(ma20, nan=1e18)
        env_buy = c <= np.nan_to_num(m13, nan=-1) * 0.92 * 1.01
        out["env_near_to_up"] = bt.simulate(o, c, env_buy, c >= np.nan_to_num(m13, nan=1e18) * 1.08, ok, years, start, max_hold=60, stop_pct=0.10)
        out["env_near_to_mid"] = bt.simulate(o, c, env_buy, c >= np.nan_to_num(m13, nan=1e18), ok, years, start, max_hold=60, stop_pct=0.10)
        out["bb_lo_to_up"] = bt.simulate(o, c, brk, ex_up, ok, years, start, max_hold=60, stop_pct=0.10)
        out["bb_lo_to_mid"] = bt.simulate(o, c, brk, ex_mid, ok, years, start, max_hold=60, stop_pct=0.10)
        out["bb_lo_to_up_nodown"] = bt.simulate(o, c, brk & (c > lo252 * 1.15), ex_up, ok, years, start, max_hold=60, stop_pct=0.10)
        prev = np.concatenate([[False], brk[:-1]])
        out["bb_bounce_to_up"] = bt.simulate(o, c, prev & (c > prevc) & (c > o), ex_up, ok, years, start, max_hold=60, stop_pct=0.10)
        eb = (c <= m13 * 0.93) & (c <= lo)
        pe = np.concatenate([[False], eb[:-1]])
        earlier = (pd.Series(eb.astype(float)).shift(3).rolling(28).sum() >= 1).to_numpy()
        out["old_rule"] = bt.simulate(o, c, pe & (c > prevc) & (c > o) & earlier, c >= np.nan_to_num(m13, nan=1e18), ok, years, start, max_hold=60, stop_pct=0.10)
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
    L = ["| 규칙 | 거래수 | 하루 평균 신호 | 승률 | 평균 | PF | 하위5% | 승률16-20 | 승률21- |", "|" + "---|" * 9]
    for k in VAR:
        if k not in res: continue
        s = res[k]
        L.append(f"| {VAR[k]} | {s['trades']:,} | {s['trades']/days:.1f} | {s['win_rate']}% | {s['avg_ret']}% | {s['profit_factor']} | {s['p5']}% | {s['win_2016_2020']}% | {s['win_2021_now']}% |")
    bt.OUT.mkdir(exist_ok=True)
    (bt.OUT / "bbsimple_report.md").write_text("\n".join(L), encoding="utf-8")
    (bt.OUT / "bbsimple_summary.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    print("\n".join(L))

if __name__ == "__main__": main()
