"""최종 후보: 빨강선(Envelope 하단) + 볼린저 하단 동시 이탈 → 두 번째 바닥 양봉 반등 매수, 매도선 비교"""
import json, sys
from concurrent.futures import ThreadPoolExecutor, ProcessPoolExecutor
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent))
import backtest as bt
from bbcombo import sim_split

EXIT = {"envup": "파랑선(+8%)", "bbup": "볼린저 상단", "upany": "파랑선 또는 볼린저 상단 (먼저 닿는 것)", "mid": "중단(13일선)",
        "split": "½ 중단 + ½ 파랑선", "splitany": "½ 중단 + ½ (파랑선·볼린저 상단)"}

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
    out = {}
    with np.errstate(invalid="ignore"):
        bull = (c > prevc) & (c > o)
        X = {"envup": c >= np.nan_to_num(m13, nan=1e18) * 1.08, "bbup": c >= np.nan_to_num(ma20 + 2 * sd, nan=1e18), "mid": c >= np.nan_to_num(m13, nan=1e18)}
        X["upany"] = X["envup"] | X["bbup"]
        for dn in (0.08, 0.07):
            eb = (c <= m13 * (1 - dn)) & (c <= ma20 - 2 * sd)
            second = (pd.Series(eb.astype(float)).shift(3).rolling(28).sum() >= 1).to_numpy()
            en = np.concatenate([[False], eb[:-1]]) & bull & second
            for xk in ("envup", "bbup", "upany", "mid"):
                out[f"{int(dn*100)}|{xk}"] = bt.simulate(o, c, en, X[xk], ok, years, start, max_hold=60, stop_pct=0.10)
            out[f"{int(dn*100)}|split"] = sim_split(o, c, en, X["mid"], X["envup"], ok, years, start)
            out[f"{int(dn*100)}|splitany"] = sim_split(o, c, en, X["mid"], X["upany"], ok, years, start)
    return out

def main():
    with ThreadPoolExecutor(8) as ex:
        data = list(ex.map(bt.download, bt.universe()))
    allt = {}
    with ProcessPoolExecutor() as ex:
        for res in ex.map(analyze, data, chunksize=20):
            for k, v in res.items(): allt.setdefault(k, []).extend(v)
    res = {k: bt.stats(v) for k, v in allt.items() if v}
    for s in res.values(): s["per_day"] = round(s["avg_ret"] / max(s["avg_hold"], 0.1), 3)
    L = ["| 빨강선 | 매도 | 거래수 | 하루 신호 | 승률 | 평균 | 중간값 | PF | 보유일 | 하루당 | 최악해 승률 |", "|" + "---|" * 11]
    for k, s in sorted(res.items(), key=lambda x: -x[1]["profit_factor"]):
        dn, xk = k.split("|")
        L.append(f"| -{dn}% | {EXIT[xk]} | {s['trades']:,} | {s['trades']/2700:.1f} | {s['win_rate']}% | {s['avg_ret']}% | {s['median_ret']}% | {s['profit_factor']} | {s['avg_hold']} | {s['per_day']}% | {min(s['by_year'].values())}% |")
    bt.OUT.mkdir(exist_ok=True)
    (bt.OUT / "envfinal_report.md").write_text("\n".join(L), encoding="utf-8")
    (bt.OUT / "envfinal_summary.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    print("\n".join(L))

if __name__ == "__main__": main()
