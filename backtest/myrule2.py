"""사용자 공식을 단계별로 고친 결과 (전 종목 10년, 다음 날 시가 체결, 손절 −10%, 60일)"""
import sys, json
from concurrent.futures import ThreadPoolExecutor, ProcessPoolExecutor
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent))
import backtest as bt
from optimize import fsim, rsi, st
MR = None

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
    m = bt.sma(c, 14); lo, up = m * 0.92, m * 1.08; ma60 = bt.sma(c, 60); r = rsi(c, 14)
    s_ = pd.Series(c); macd = (s_.ewm(span=12, adjust=False).mean() - s_.ewm(span=26, adjust=False).mean()).to_numpy()
    ma20 = bt.sma(c, 20); sd = pd.Series(c).rolling(20).std().to_numpy(); prev = np.concatenate([[np.nan], c[:-1]])
    sh = lambda x: np.concatenate([[False], x[:-1]])
    mr = np.array([(MR.get(x) or [None, None, np.nan])[2] if MR.get(x) else np.nan for x in d.index.strftime("%Y%m%d")], float)
    hi60 = pd.Series(h).rolling(60, min_periods=1).max().to_numpy()
    out = {}
    with np.errstate(invalid="ignore"):
        down = (c < ma60) & (ma60 < np.concatenate([[np.nan], ma60[:-1]])) & (macd < 0)
        sell = (c > up) & (r >= 70); Xm = c >= np.nan_to_num(m, nan=1e18); Xbb = c >= np.nan_to_num(ma20 + 2 * sd, nan=1e18)
        bull = (c > prev) & (c > o)
        b0 = (c < lo) & (r <= 40) & ~down
        b1 = (c < lo) & (r <= 40)
        b2 = sh(b1 & (c <= ma20 - 2 * sd)) & bull
        sec = lambda eb: (pd.Series(eb.astype(float)).shift(3).rolling(28).sum() >= 1).to_numpy()
        e3 = b1 & (c <= ma20 - 2 * sd); b3 = sh(e3) & bull & sec(e3)
        e4 = (c < lo) & (r <= 30) & (c <= ma20 - 2 * sd); b4 = sh(e4) & bull & sec(e4)
        crash = mr <= -0.05; dd = c <= hi60 * 0.75
        out["0. 보내 주신 공식 그대로"] = fsim(o, c, b0, ok, years, start, sell)
        out["1. 매도를 검정선(14일 중심)으로"] = fsim(o, c, b0, ok, years, start, Xm)
        out["2. + 하락 구간 제외 빼기"] = fsim(o, c, b1, ok, years, start, Xm)
        out["3. + 볼린저 하단 동시 이탈 · 다음 날 양봉 확인 후 매수"] = fsim(o, c, b2, ok, years, start, Xm)
        out["4. + 두 번째 바닥만"] = fsim(o, c, b3, ok, years, start, Xm)
        out["5. + RSI 40 → 30"] = fsim(o, c, b4, ok, years, start, Xm)
        out["6. 4번 + 코스피 급락장(20일 −5%↓)"] = fsim(o, c, b3 & crash, ok, years, start, Xm)
        out["7. 4번 + 급락장 + 60일 고점 −25%↓"] = fsim(o, c, b3 & crash & dd, ok, years, start, Xm)
        out["8. 5번 + 급락장"] = fsim(o, c, b4 & crash, ok, years, start, Xm)
        out["참고: 4번 · 볼린저 상단 매도"] = fsim(o, c, b3, ok, years, start, Xbb)
        out["참고: 4번 · 손절 −15%"] = fsim(o, c, b3, ok, years, start, Xm, stop=0.15)
    return out

def main():
    with ThreadPoolExecutor(8) as ex: data = list(ex.map(bt.download, bt.universe()))
    allt = {}
    with ProcessPoolExecutor() as ex:
        for res in ex.map(analyze, data, chunksize=20):
            for k, v in res.items(): allt.setdefault(k, []).extend(v)
    res = {k: st(v) for k, v in allt.items() if v}
    L = ["| 단계 | 하루 신호 | 승률 | 평균 | PF | 보유일 | 검증 21~ 승률/평균/PF | 최악해 |", "|" + "---|" * 8]
    for k, s in res.items():
        a, e = s["all"], s["test"] or {}
        L.append(f"| {k} | {a['n']/2700:.1f} | {a['win']}% | {a['avg']}% | {a['pf']} | {a['hold']} | {e.get('win','-')}% / {e.get('avg','-')}% / PF {e.get('pf','-')} | {s['worst']}% |")
    bt.OUT.mkdir(exist_ok=True); (bt.OUT / "myrule2_report.md").write_text("\n".join(L), encoding="utf-8"); print("\n".join(L))

if __name__ == "__main__": main()
