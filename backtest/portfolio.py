"""자동매매 계좌 시뮬레이션 (전 종목 10년) — 원금을 K칸으로 나눠 동시에 최대 K종목, 수익은 다시 투자(복리)
신호가 많은 날은 '60일 고점 대비 많이 빠진 순'으로 빈 칸만큼 매수. 다음 날 시가 매수 · 수수료·세금 0.25% 포함
방식: 수익 우선(½ +4% · ½ 고점 −5% · 손절 −15%) / 신호 우선(10일 −10% 첫 반등 · 10일선 매도 · 손절 −10%) / 기존(14일 두 번째 바닥 · 파랑선)"""
import sys, json
from concurrent.futures import ThreadPoolExecutor, ProcessPoolExecutor
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent))
import backtest as bt
from optimize import rsi
MR = None

def trades(o, h, c, dates, entry, ok, start, score, ex=None, tp=0, trail=0, stop=0.10, hold=60):
    n = len(c); out = []; last = -1
    for i in np.flatnonzero(entry & ok):
        if i < start or i <= last or i + 2 >= n: continue
        e = i + 1; px = o[e]; j = e; half = False; peak = px; r1 = 0.0
        while j < n - 1:
            peak = max(peak, h[j])
            if tp and not half and h[j] >= px * (1 + tp):
                r1 = max(px * (1 + tp), o[j]) / px - 1; half = True
            if half and (c[j] <= peak * (1 - trail) or c[j] <= px): break
            if ex is not None and ex[j]: break
            if not half and c[j] <= px * (1 - stop): break
            if j - e + 1 >= hold: break
            j += 1
        xp = o[j + 1] if j + 1 < n else c[j]
        r = (0.5 * r1 + 0.5 * (xp / px - 1) if half else xp / px - 1) - bt.COST
        if abs(r) < 5: out.append((dates[e], dates[min(j + 1, n - 1)], float(r), float(score[i])))
        last = j
    return out

def analyze(args):
    global MR
    code, name, d = args
    if d is None or len(d) < 400: return {}
    if MR is None:
        try: MR = json.load(open(bt.OUT / "_kospi.json"))
        except Exception: MR = {}
    o, h, c, v = (d[k].to_numpy(float) for k in ("Open", "High", "Close", "Volume"))
    dates = d.index.strftime("%Y%m%d").to_numpy(); n = len(c)
    start = int(np.searchsorted(d.index.values, np.datetime64(bt.START_TRADE)))
    if start >= n - 30: return {}
    ok = (bt.sma(c * v, 20) >= bt.MIN_VALUE) & (c >= bt.MIN_PRICE)
    ma20 = bt.sma(c, 20); sd = pd.Series(c).rolling(20).std().to_numpy(); prev = np.concatenate([[np.nan], c[:-1]]); r = rsi(c, 14)
    sh = lambda x: np.concatenate([[False], x[:-1]])
    mr = np.array([(MR.get(x) or [None, None, np.nan])[2] if MR.get(x) else np.nan for x in dates], float)
    hi60 = pd.Series(h).rolling(60, min_periods=1).max().to_numpy(); score = c / hi60
    out = {}
    with np.errstate(invalid="ignore"):
        bull = (c > prev) & (c > o)
        m14 = bt.sma(c, 14); e14 = (c <= m14 * 0.92) & (c <= ma20 - 2 * sd)
        sec = (pd.Series(e14.astype(float)).shift(3).rolling(28).sum() >= 1).to_numpy()
        P = sh(e14 & (r <= 40)) & bull & sec & (mr <= -0.05) & (c <= hi60 * 0.75)
        out["수익 우선"] = trades(o, h, c, dates, P, ok, start, score, tp=.04, trail=.05, stop=.15)
        m10 = bt.sma(c, 10); e10 = (c <= m10 * 0.90) & (c <= ma20 - 2 * sd)
        out["신호 우선"] = trades(o, h, c, dates, sh(e10) & bull, ok, start, score, ex=c >= np.nan_to_num(m10, nan=1e18))
        out["기존"] = trades(o, h, c, dates, sh(e14) & bull & sec, ok, start, score, ex=c >= np.nan_to_num(m14 * 1.08, nan=1e18))
    return out

def run(tr, K, order="deep"):
    import random
    rnd = random.Random(7)
    key = {"deep": lambda t: (t[0], t[3]), "shallow": lambda t: (t[0], -t[3]), "random": lambda t: (t[0], rnd.random())}[order]
    tr = sorted(tr, key=key)
    cash, held, eq_hist, taken, rs = 1.0, [], [], 0, []
    by_day = {}
    for t in tr: by_day.setdefault(t[0], []).append(t)
    days = sorted(set([t[0] for t in tr] + [t[1] for t in tr]))
    for dday in days:
        for p in [p for p in held if p[0] <= dday]:      # 오늘 매도된 것 정산
            cash += p[1] * (1 + p[2]); held.remove(p)
        equity = cash + sum(p[1] for p in held)
        for t in by_day.get(dday, []):
            if len(held) >= K: break
            amt = equity / K
            if amt > cash: amt = cash
            if amt <= 0: break
            cash -= amt; held.append((t[1], amt, t[2])); taken += 1; rs.append(t[2])
        eq_hist.append((dday, cash + sum(p[1] for p in held)))
    eq = pd.Series([e for _, e in eq_hist], index=pd.to_datetime([d for d, _ in eq_hist]))
    yearly = eq.resample("YE").last(); yr = (yearly / yearly.shift(1).fillna(1.0) - 1) * 100
    yrs = (eq.index[-1] - pd.Timestamp(bt.START_TRADE)).days / 365.25
    cagr = (eq.iloc[-1] ** (1 / yrs) - 1) * 100
    mdd = ((eq / eq.cummax()) - 1).min() * 100
    e21 = eq[eq.index >= "2021-01-01"]; base = eq[eq.index < "2021-01-01"].iloc[-1] if (eq.index < "2021-01-01").any() else 1.0
    y21 = (e21.index[-1] - pd.Timestamp("2021-01-01")).days / 365.25
    cagr21 = ((e21.iloc[-1] / base) ** (1 / y21) - 1) * 100
    return {"avg_taken": round(float(np.mean(rs)) * 100, 2), "avg_all": round(float(np.mean([t[2] for t in tr])) * 100, 2), "final": round(float(eq.iloc[-1]), 2), "cagr": round(cagr, 1), "cagr21": round(cagr21, 1), "mdd": round(float(mdd), 1), "trades": taken,
            "yearly": {str(k.year): round(float(v), 1) for k, v in yr.items()}}

def main():
    with ThreadPoolExecutor(8) as ex: data = list(ex.map(bt.download, bt.universe()))
    allt = {}
    with ProcessPoolExecutor() as ex:
        for res in ex.map(analyze, data, chunksize=20):
            for k, v in res.items(): allt.setdefault(k, []).extend(v)
    res = {}
    L = ["| 방식 | 고르는 순서 | 동시 보유 | 10년 뒤 원금 배수 | 연평균(전체) | 연평균(2021~) | 최대 낙폭 | 매매 수 | 산 거래 평균 | 전체 신호 평균 |", "|" + "---|" * 10]
    ON = {"deep": "많이 빠진 순", "shallow": "덜 빠진 순", "random": "무작위"}
    for k, tr in allt.items():
        for order in ("deep", "shallow", "random"):
            for K in (5, 10, 20):
                s = run(tr, K, order); res[f"{k}|{K}" if order == "deep" else f"{k}|{K}|{order}"] = s
                L.append(f"| {k} | {ON[order]} | {K}종목 | {s['final']}배 | {s['cagr']}% | {s['cagr21']}% | {s['mdd']}% | {s['trades']:,} | {s['avg_taken']}% | {s['avg_all']}% |")
    L += ["", "## 해마다 수익률 (동시 10종목)", "| 방식 | " + " | ".join(sorted(res[next(iter(allt)) + '|10']['yearly'])) + " |", "|" + "---|" * (1 + len(res[next(iter(allt)) + '|10']['yearly']))]
    for k in allt:
        y = res[f"{k}|10"]["yearly"]; L.append(f"| {k} | " + " | ".join(f"{y[t]}%" for t in sorted(y)) + " |")
    bt.OUT.mkdir(exist_ok=True); (bt.OUT / "portfolio_report.md").write_text("\n".join(L), encoding="utf-8"); print("\n".join(L))

if __name__ == "__main__": main()
