"""사용자 공식 (TradingView Pine) 검증 — 전 종목 10년, 다음 날 시가 체결, 손절 −10%, 최대 60일
매수: 종가 < Envelope(14) 하단 −8% · RSI(14) ≤ 40 · 하락 구간 아님
하락 구간: 종가 < 60일선 · 60일선 하락 중 · MACD(12,26) < 0
매도: 종가 > 상단 +8% · RSI ≥ 70"""
import sys
from concurrent.futures import ThreadPoolExecutor, ProcessPoolExecutor
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent))
import backtest as bt
from optimize import fsim, rsi, st

def analyze(args):
    code, name, d = args
    if d is None or len(d) < 400: return {}
    o, h, c, v = (d[k].to_numpy(float) for k in ("Open", "High", "Close", "Volume"))
    years = d.index.year.to_numpy(); n = len(c)
    start = int(np.searchsorted(d.index.values, np.datetime64(bt.START_TRADE)))
    if start >= n - 30: return {}
    ok = (bt.sma(c * v, 20) >= bt.MIN_VALUE) & (c >= bt.MIN_PRICE)
    m = bt.sma(c, 14); lo, up = m * 0.92, m * 1.08; ma60 = bt.sma(c, 60); r = rsi(c, 14)
    ema = lambda k: pd.Series(c).ewm(span=k, adjust=False).mean().to_numpy()
    macd = ema(12) - ema(26)
    ma20 = bt.sma(c, 20); sd = pd.Series(c).rolling(20).std().to_numpy(); prev = np.concatenate([[np.nan], c[:-1]])
    sh = lambda x: np.concatenate([[False], x[:-1]])
    out = {}
    with np.errstate(invalid="ignore"):
        down = (c < ma60) & (ma60 < np.concatenate([[np.nan], ma60[:-1]])) & (macd < 0)
        buy = (c < lo) & (r <= 40) & ~down
        sell = (c > up) & (r >= 70)
        Xm = c >= np.nan_to_num(m, nan=1e18); Xu = c >= np.nan_to_num(up, nan=1e18)
        out["① 공식 그대로 (매도: 상단+RSI≥70)"] = fsim(o, c, buy, ok, years, start, sell)
        out["② 공식 매수 · 검정선 매도"] = fsim(o, c, buy, ok, years, start, Xm)
        out["③ 공식 매수 · 파랑선 매도"] = fsim(o, c, buy, ok, years, start, Xu)
        out["④ 공식 매수 · 검정선 또는 (상단+RSI≥70)"] = fsim(o, c, buy, ok, years, start, Xm | sell)
        out["⑤ 하락 구간 필터 없이 (비교용) · 검정선"] = fsim(o, c, (c < lo) & (r <= 40), ok, years, start, Xm)
        out["⑥ 하락 구간에서만 (비교용) · 검정선"] = fsim(o, c, (c < lo) & (r <= 40) & down, ok, years, start, Xm)
        bounce = sh(buy) & (c > prev) & (c > o)
        out["⑦ 공식 매수 + 다음 날 양봉 확인 · 검정선"] = fsim(o, c, bounce, ok, years, start, Xm)
        bb = sh(buy & (c <= ma20 - 2 * sd)) & (c > prev) & (c > o)
        out["⑧ 공식 + 볼린저 하단 + 양봉 확인 · 검정선"] = fsim(o, c, bb, ok, years, start, Xm)
        # 참고: 앱 기존 규칙 (14일)
        eb = (c <= lo) & (c <= ma20 - 2 * sd); b2 = sh(eb) & (c > prev) & (c > o) & (pd.Series(eb.astype(float)).shift(3).rolling(28).sum() >= 1).to_numpy()
        out["참고: 앱 규칙 (14일·두 번째 바닥) · 검정선"] = fsim(o, c, b2, ok, years, start, Xm)
        out["참고: 앱 규칙 + 하락 구간 제외 · 검정선"] = fsim(o, c, b2 & ~down, ok, years, start, Xm)
    return out

def main():
    with ThreadPoolExecutor(8) as ex: data = list(ex.map(bt.download, bt.universe()))
    allt = {}
    with ProcessPoolExecutor() as ex:
        for res in ex.map(analyze, data, chunksize=20):
            for k, v in res.items(): allt.setdefault(k, []).extend(v)
    res = {k: st(v) for k, v in allt.items() if v}
    L = ["| 조건 | 하루 신호 | 승률 | 평균 | PF | 보유일 | 검증 21~ 승률/평균/PF | 최악해 |", "|" + "---|" * 8]
    for k, s in res.items():
        a, e = s["all"], s["test"] or {}
        L.append(f"| {k} | {a['n']/2700:.1f} | {a['win']}% | {a['avg']}% | {a['pf']} | {a['hold']} | {e.get('win','-')}% / {e.get('avg','-')}% / PF {e.get('pf','-')} | {s['worst']}% |")
    bt.OUT.mkdir(exist_ok=True); (bt.OUT / "myrule_report.md").write_text("\n".join(L), encoding="utf-8"); print("\n".join(L))

if __name__ == "__main__": main()
