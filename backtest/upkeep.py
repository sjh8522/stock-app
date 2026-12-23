"""상승 추세에서는 매도 신호를 내지 않으면? (전 종목 10년)
상승 추세 = 종가 > 60일선 · 60일선 상승(5일 전보다) · MACD(12,26) > 0
상승 추세인 날은 매도 조건(파랑선·검정선·추적 매도)을 무시하고 들고 감. 손절(−10/−15%)과 최대 60일은 그대로"""
import sys, json
from concurrent.futures import ThreadPoolExecutor, ProcessPoolExecutor
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent))
import backtest as bt
from optimize import rsi, st
MR = None

def sim(o, h, c, entry, ok, years, start, ex, up=None, tp=0, trail=0, stop=0.10, hold=60):
    n = len(c); out = []; last = -1
    for i in np.flatnonzero(entry & ok):
        if i < start or i <= last or i + 2 >= n: continue
        e = i + 1; px = o[e]; j = e; half = False; peak = px; r1 = 0.0
        while j < n - 1:
            peak = max(peak, h[j]); keep = up is not None and up[j]
            if tp and not half and h[j] >= px * (1 + tp):
                r1 = max(px * (1 + tp), o[j]) / px - 1; half = True
                if not trail: break
            if half and trail and not keep and (c[j] <= peak * (1 - trail) or c[j] <= px): break
            if not tp and not keep and ex[j]: break
            if not half and c[j] <= px * (1 - stop): break
            if j - e + 1 >= hold: break
            j += 1
        xp = o[j + 1] if j + 1 < n else c[j]
        if tp and half and not trail: r = r1
        elif tp and half: r = 0.5 * r1 + 0.5 * (xp / px - 1)
        else: r = xp / px - 1
        r -= bt.COST
        if abs(r) < 5: out.append((int(years[e]), r, j + 1 - e))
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
    years = d.index.year.to_numpy(); n = len(c)
    start = int(np.searchsorted(d.index.values, np.datetime64(bt.START_TRADE)))
    if start >= n - 30: return {}
    ok = (bt.sma(c * v, 20) >= bt.MIN_VALUE) & (c >= bt.MIN_PRICE)
    m = bt.sma(c, 14); lo = m * 0.92; r = rsi(c, 14); ma60 = bt.sma(c, 60)
    s_ = pd.Series(c); macd = (s_.ewm(span=12, adjust=False).mean() - s_.ewm(span=26, adjust=False).mean()).to_numpy()
    ma20 = bt.sma(c, 20); sd = pd.Series(c).rolling(20).std().to_numpy(); prev = np.concatenate([[np.nan], c[:-1]])
    sh = lambda x: np.concatenate([[False], x[:-1]])
    mr = np.array([(MR.get(x) or [None, None, np.nan])[2] if MR.get(x) else np.nan for x in d.index.strftime("%Y%m%d")], float)
    hi60 = pd.Series(h).rolling(60, min_periods=1).max().to_numpy()
    with np.errstate(invalid="ignore"):
        up = (c > ma60) & (ma60 > np.concatenate([np.full(5, np.nan), ma60[:-5]])) & (macd > 0)
        e_ = (c < lo) & (c <= ma20 - 2 * sd)
        sec = (pd.Series(e_.astype(float)).shift(3).rolling(28).sum() >= 1).to_numpy()
        A = sh(e_) & (c > prev) & (c > o) & sec                          # 기존·신호 (두 번째 바닥)
        P = sh(e_ & (r <= 40)) & (c > prev) & (c > o) & sec & (mr <= -0.05) & (c <= hi60 * 0.75)   # 수익 우선
        Xu = c >= np.nan_to_num(m * 1.08, nan=1e18); Xm = c >= np.nan_to_num(m, nan=1e18)
        return {
            "수익 우선 | 지금 (½ +4% · ½ 고점 −5%)": sim(o, h, c, P, ok, years, start, None, tp=.04, trail=.05, stop=.15),
            "수익 우선 | 상승 추세면 남은 ½ 매도 안 함": sim(o, h, c, P, ok, years, start, None, up=up, tp=.04, trail=.05, stop=.15),
            "기존 | 지금 (파랑선 매도)": sim(o, h, c, A, ok, years, start, Xu),
            "기존 | 상승 추세면 파랑선 매도 안 함": sim(o, h, c, A, ok, years, start, Xu, up=up),
            "기존·검정선 | 지금 (검정선 매도)": sim(o, h, c, A, ok, years, start, Xm),
            "기존·검정선 | 상승 추세면 검정선 매도 안 함": sim(o, h, c, A, ok, years, start, Xm, up=up),
        }

def main():
    with ThreadPoolExecutor(8) as ex: data = list(ex.map(bt.download, bt.universe()))
    allt = {}
    with ProcessPoolExecutor() as ex:
        for res in ex.map(analyze, data, chunksize=20):
            for k, v in res.items(): allt.setdefault(k, []).extend(v)
    res = {k: st(v) for k, v in allt.items() if v}
    L = ["| 방식 | 매도 | 거래 | 승률 | 거래당 | PF | 보유일 | 검증 21~ 승률/거래당/PF | 최악해 |", "|" + "---|" * 9]
    for k, s in res.items():
        a, e = s["all"], s["test"]
        L.append(f"| {k.split(' | ')[0]} | {k.split(' | ')[1]} | {a['n']:,} | {a['win']}% | {a['avg']}% | {a['pf']} | {a['hold']} | {e['win']}% / {e['avg']}% / {e['pf']} | {s['worst']}% |")
    bt.OUT.mkdir(exist_ok=True); (bt.OUT / "upkeep_report.md").write_text("\n".join(L), encoding="utf-8"); print("\n".join(L))

if __name__ == "__main__": main()
