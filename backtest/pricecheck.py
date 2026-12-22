"""목록의 선매수·목표(선매도)·손절 숫자가 실제와 얼마나 맞는지 (전 종목 10년, 2021~ 포함)
신호일(반등일) 기준 예상값 vs 실제 체결: 매수가 = 다음 날 시가, 매도가 = 매도 조건 다음 날 시가"""
import json, sys
from concurrent.futures import ThreadPoolExecutor, ProcessPoolExecutor
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent))
import backtest as bt

MODES = {"p": dict(n=13, dn=0.08, sec=True, mid=True, mkt=True, dd=True), "s": dict(n=10, dn=0.10, sec=False, mid=True, mkt=False, dd=False),
         "o": dict(n=13, dn=0.08, sec=True, mid=False, mkt=False, dd=False)}
MR = {}

def analyze(args):
    global MR
    code, name, d = args
    if d is None or len(d) < 400: return {}
    if not MR:
        try: MR = json.load(open(bt.OUT / "_kospi.json"))
        except Exception: MR = {"x": 1}
    o, h, c = d["Open"].to_numpy(float), d["High"].to_numpy(float), d["Close"].to_numpy(float); v = d["Volume"].to_numpy(float)
    start = int(np.searchsorted(d.index.values, np.datetime64(bt.START_TRADE))); n = len(c)
    ok = (bt.sma(c * v, 20) >= bt.MIN_VALUE) & (c >= bt.MIN_PRICE)
    ma = bt.sma(c, 20); sd = pd.Series(c).rolling(20).std().to_numpy(); prev = np.concatenate([[np.nan], c[:-1]])
    dates = d.index.strftime("%Y%m%d"); mr = np.array([(MR.get(x) or [None, None, None])[2] if isinstance(MR.get(x), list) else np.nan for x in dates], float)
    out = {}
    with np.errstate(invalid="ignore"):
        for k, M in MODES.items():
            m = bt.sma(c, M["n"]); lo = m * (1 - M["dn"]); up = m * 1.08
            eb = (c <= lo) & (c <= ma - 2 * sd)
            bounce = np.concatenate([[False], eb[:-1]]) & (c > prev) & (c > o)
            ent = bounce.copy()
            if M["sec"]: ent &= (pd.Series(eb.astype(float)).shift(3).rolling(28).sum() >= 1).to_numpy()
            if M["mkt"]: ent &= mr <= -0.05
            if M["dd"]: ent &= c <= pd.Series(h).rolling(60, min_periods=1).max().to_numpy() * 0.75
            line = m if M["mid"] else up
            rows = []; last = -1
            for i in np.flatnonzero(ent & ok):
                if i < start or i <= last or i + 2 >= n: continue
                # 대기일(전날, 이탈일) 기준 예상: 앱의 '반등 확인가' = 이탈일 종가, 목표 = 이탈일 매도선, 손절 = 확인가 × 0.9
                w = i - 1; e = i + 1; px = o[e]; j = e
                while j < n - 1 and not (c[j] >= line[j] or c[j] <= px * 0.9 or j - e + 1 >= 60): j += 1
                xp = o[j + 1] if j + 1 < n else c[j]
                hit = "target" if c[j] >= line[j] else "stop" if c[j] <= px * 0.9 else "time"
                rows.append((int(d.index[e].year), px / c[w], px / c[i], xp / line[i], xp / line[w], xp / px, hit, (px * 0.9) / (c[w] * 0.9)))
                last = j
            out[k] = rows
    return out

def main():
    with ThreadPoolExecutor(8) as ex: data = list(ex.map(bt.download, bt.universe()))
    allr = {}
    with ProcessPoolExecutor() as ex:
        for res in ex.map(analyze, data, chunksize=20):
            for k, v in res.items(): allr.setdefault(k, []).extend(v)
    L = ["| 방식 | 거래 | 실제 매수가 ÷ 이탈일 종가 (중간값) | 실제 매수가 ÷ 반등일 종가 | 실제 매도가 ÷ 반등일 매도선 | 실제 매도가 ÷ 이탈일 매도선 | 목표 도달 | 손절 | 기간만료 |", "|" + "---|" * 9]
    res = {}
    for k, rows in allr.items():
        a = np.array([r[1:6] for r in rows], float); hit = [r[6] for r in rows]
        q = lambda x: f"{np.median(x):.3f} (25~75%: {np.percentile(x,25):.3f}~{np.percentile(x,75):.3f})"
        res[k] = {"n": len(rows), "buy_vs_wait_close": np.median(a[:, 0]), "buy_vs_bounce_close": np.median(a[:, 1]), "sell_vs_line_bounce": np.median(a[:, 2]),
                  "sell_vs_line_wait": np.median(a[:, 3]), "target_rate": hit.count("target") / len(hit), "stop_rate": hit.count("stop") / len(hit),
                  "sell_target_only": float(np.median(a[[h == "target" for h in hit], 2]))}
        L.append(f"| {k} | {len(rows):,} | {q(a[:,0])} | {q(a[:,1])} | {q(a[:,2])} | {q(a[:,3])} | {hit.count('target')/len(hit)*100:.1f}% | {hit.count('stop')/len(hit)*100:.1f}% | {hit.count('time')/len(hit)*100:.1f}% |")
    L.append(""); L.append("목표 도달 거래만: 실제 매도가 ÷ 반등일 매도선 중간값 " + ", ".join(f"{k} {v['sell_target_only']:.3f}" for k, v in res.items()))
    bt.OUT.mkdir(exist_ok=True)
    (bt.OUT / "pricecheck_report.md").write_text("\n".join(L), encoding="utf-8")
    (bt.OUT / "pricecheck_summary.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    print("\n".join(L))

if __name__ == "__main__": main()
