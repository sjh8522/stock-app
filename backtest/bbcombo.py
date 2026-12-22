"""매수 조건 × 매도 조건 조합 검증 (전 종목 10년, 손절 -10%, 최대 60거래일, 다음 날 시가 체결)
매수
  A 볼린저 하단 이탈 즉시
  B 볼린저 하단 이탈 다음 날 양봉 반등
  C 볼린저 하단 이탈 · 두 번째 바닥 반등 (3~30일 전에도 이탈)
  D 매수선(Envelope -7%) + 볼린저 하단 이탈 · 반등
  E 매수선(Envelope -7%) + 볼린저 하단 이탈 · 두 번째 바닥 반등 (이전 규칙)
매도
  mid13  Envelope 중심선(13일선)
  mid20  볼린저 중심선(20일선)
  up     볼린저 상단
  split  절반은 20일선, 나머지 절반은 볼린저 상단 (분할 매도)
  splitB 절반은 13일선, 나머지 절반은 볼린저 상단"""
import json, sys
from concurrent.futures import ThreadPoolExecutor, ProcessPoolExecutor
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent))
import backtest as bt

ENTRY = {"A": "하단 이탈 즉시", "B": "하단 이탈 → 양봉 반등", "C": "하단 · 두 번째 바닥 반등",
         "D": "매수선+하단 · 반등", "E": "매수선+하단 · 두 번째 바닥 (이전)"}
EXIT = {"mid13": "13일선(Envelope 중심)", "mid20": "20일선(볼린저 중심)", "up": "볼린저 상단",
        "split": "½ 20일선 + ½ 상단", "splitB": "½ 13일선 + ½ 상단"}
STOP, HOLD = 0.10, 60


def sim_split(o, c, entry, ex1, ex2, ok, years, start):
    """절반은 ex1, 나머지는 ex2 에서 매도. 손절·기간은 남은 수량 전체에 적용"""
    n, out, i = len(c), [], start
    while i < n - 2:
        if not (entry[i] and ok[i]): i += 1; continue
        e = i + 1; px = o[e]; j = e; half = None; r1 = None
        while j < n - 1:
            stop = c[j] <= px * (1 - STOP); held = j - e + 1
            if half is None and ex1[j] and not stop:
                half = j; r1 = o[j + 1] / px - 1
            if (half is not None and ex2[j]) or stop or held >= HOLD: break
            j += 1
        r2 = (o[j + 1] if j < n - 1 else c[j]) / px - 1
        if half is None: r1 = r2
        r = 0.5 * r1 + 0.5 * r2 - bt.COST
        if abs(r) < 5: out.append((years[e], r, j + 1 - e))
        i = j + 1
    return out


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
    out = {}
    with np.errstate(invalid="ignore"):
        bb = c <= np.nan_to_num(lo, nan=-1)
        env = bb & (c <= m13 * 0.93)
        bull = (c > prevc) & (c > o)
        def bounce(x): return np.concatenate([[False], x[:-1]]) & bull
        def second(x): return (pd.Series(x.astype(float)).shift(3).rolling(28).sum() >= 1).to_numpy()
        ent = {"A": bb, "B": bounce(bb), "C": bounce(bb) & second(bb), "D": bounce(env), "E": bounce(env) & second(env)}
        X = {"mid13": c >= np.nan_to_num(m13, nan=1e18), "mid20": c >= np.nan_to_num(ma20, nan=1e18), "up": c >= np.nan_to_num(up, nan=1e18)}
        for ek, en in ent.items():
            for xk in ("mid13", "mid20", "up"):
                out[f"{ek}|{xk}"] = bt.simulate(o, c, en, X[xk], ok, years, start, max_hold=HOLD, stop_pct=STOP)
            out[f"{ek}|split"] = sim_split(o, c, en, X["mid20"], X["up"], ok, years, start)
            out[f"{ek}|splitB"] = sim_split(o, c, en, X["mid13"], X["up"], ok, years, start)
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
    for k, s in res.items():
        s["per_day"] = round(s["avg_ret"] / max(s["avg_hold"], 0.1), 3)
    L = ["| 매수 | 매도 | 거래수 | 하루 신호 | 승률 | 평균 | 중간값 | PF | 보유일 | 하루당 | 최악해 승률 |", "|" + "---|" * 11]
    for k, s in sorted(res.items(), key=lambda x: -x[1]["profit_factor"]):
        ek, xk = k.split("|")
        worst = min(s["by_year"].values()) if s.get("by_year") else 0
        L.append(f"| {ENTRY[ek]} | {EXIT[xk]} | {s['trades']:,} | {s['trades']/days:.1f} | {s['win_rate']}% | {s['avg_ret']}% | {s['median_ret']}% | {s['profit_factor']} | {s['avg_hold']} | {s['per_day']}% | {worst}% |")
    bt.OUT.mkdir(exist_ok=True)
    (bt.OUT / "bbcombo_report.md").write_text("\n".join(L), encoding="utf-8")
    (bt.OUT / "bbcombo_summary.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__": main()
