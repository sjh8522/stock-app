"""승률 70~80% + 목표 수익 3% 만들기: 목표가(지정가) 매도 + 손절 폭 + 보유 기간 조합 (전 종목 10년)
체결: 신호 다음 날 시가 매수 → 이후 고가가 목표가 이상이면 목표가에 매도 (지정가), 종가가 손절가 이하면 다음 날 시가 매도"""
import sys, json, itertools
from concurrent.futures import ThreadPoolExecutor, ProcessPoolExecutor
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent))
import backtest as bt
from optimize import rsi, st
MR = None

def sim(o, h, c, entry, ok, years, start, tp, stop, hold, mid=None):
    n = len(c); out = []; last = -1
    for i in np.flatnonzero(entry & ok):
        if i < start or i <= last or i + 2 >= n: continue
        e = i + 1; px = o[e]; j = e; xp = None
        while j < n - 1:
            if tp and h[j] >= px * (1 + tp): xp = max(px * (1 + tp), o[j]) if j > e else px * (1 + tp); break   # 갭 상승이면 시가에 체결
            if mid is not None and c[j] >= mid[j]: xp = o[j + 1]; break
            if stop and c[j] <= px * (1 - stop): xp = o[j + 1]; break
            if j - e + 1 >= hold: xp = o[j + 1]; break
            j += 1
        if xp is None: xp = c[j]
        r = xp / px - 1 - bt.COST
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
    m = bt.sma(c, 14); lo = m * 0.92; r = rsi(c, 14)
    ma20 = bt.sma(c, 20); sd = pd.Series(c).rolling(20).std().to_numpy(); prev = np.concatenate([[np.nan], c[:-1]])
    sh = lambda x: np.concatenate([[False], x[:-1]])
    mr = np.array([(MR.get(x) or [None, None, np.nan])[2] if MR.get(x) else np.nan for x in d.index.strftime("%Y%m%d")], float)
    hi60 = pd.Series(h).rolling(60, min_periods=1).max().to_numpy()
    out = {}
    with np.errstate(invalid="ignore"):
        bull = (c > prev) & (c > o)
        e = (c < lo) & (r <= 40) & (c <= ma20 - 2 * sd)
        sec = (pd.Series(e.astype(float)).shift(3).rolling(28).sum() >= 1).to_numpy()
        A = sh(e) & bull & sec                         # 수정판 기본 (두 번째 바닥)
        B = A & (mr <= -0.05) & (c <= hi60 * 0.75)     # 수정판 + 급락장 + 60일 고점 −25%
        C = sh(e) & bull                               # 첫 반등도 (신호 많음)
        for (ek, en), tp, stop, hold in itertools.product((("기본", A), ("급락장", B), ("첫반등포함", C)), (0.02, 0.03, 0.04, 0.05), (0.05, 0.07, 0.10, 0.15, 0), (10, 20, 60)):
            out[f"{ek}|+{int(tp*100)}%|{'손절 없음' if not stop else f'손절 -{int(stop*100)}%'}|{hold}일"] = sim(o, h, c, en, ok, years, start, tp, stop, hold)
        out["기본|검정선 매도(참고)|손절 -10%|60일"] = sim(o, h, c, A, ok, years, start, 0, 0.10, 60, mid=m)
        out["급락장|검정선 매도(참고)|손절 -10%|60일"] = sim(o, h, c, B, ok, years, start, 0, 0.10, 60, mid=m)
    return out

def main():
    with ThreadPoolExecutor(8) as ex: data = list(ex.map(bt.download, bt.universe()))
    allt = {}
    with ProcessPoolExecutor() as ex:
        for res in ex.map(analyze, data, chunksize=20):
            for k, v in res.items(): allt.setdefault(k, []).extend(v)
    res = {k: st(v) for k, v in allt.items() if v}
    H = "| 매수 | 목표 | 손절 | 최대 보유 | 하루 신호 | 승률 | 거래당 | PF | 보유일 | 검증 21~ 승률/거래당 | 최악해 승률 |\n|" + "---|" * 11
    row = lambda k, s: "| " + " | ".join(k.split("|")) + f" | {s['all']['n']/2700:.1f} | {s['all']['win']}% | {s['all']['avg']}% | {s['all']['pf']} | {s['all']['hold']} | {s['test']['win']}% / {s['test']['avg']}% | {s['worst']}% |"
    ks = sorted(res, key=lambda k: -res[k]["test"]["avg"])
    good = [k for k in ks if res[k]["test"]["win"] >= 70 and res[k]["test"]["avg"] > 0]
    L = ["# 승률 70%↑ · 목표 +3% 조합", "", "## 검증 기간(2021~) 승률 70% 이상 + 이익인 조합 (거래당 수익 순)", H] + [row(k, res[k]) for k in good[:25]]
    L += ["", "## 목표 +3% 전체 (검증 거래당 순)", H] + [row(k, res[k]) for k in ks if "|+3%|" in k or "참고" in k]
    bt.OUT.mkdir(exist_ok=True); (bt.OUT / "tp3_report.md").write_text("\n".join(L), encoding="utf-8"); print("\n".join(L))

if __name__ == "__main__": main()
