"""계좌 기준으로 더 좋은 공식 찾기 (전 종목 10년, 원금 K칸 · 복리 · 수수료 0.25%)
사용자 실제 실적(2026)의 큰 수익은 삼성전자·SKC·두산로보틱스 같은 '대형주 상승 추세'를 길게 들고 간 데서 나옴
→ 반등 매매(지금 앱)와 추세 매매를 같은 계좌 기준으로 비교"""
import sys, json, itertools
from concurrent.futures import ThreadPoolExecutor, ProcessPoolExecutor
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent))
import backtest as bt
from optimize import rsi
from portfolio import run
MR = None

def trades(o, h, c, dates, entry, ok, start, score, ex=None, trail=0, stop=0.10, hold=60, tp=0, half_trail=0):
    n = len(c); out = []; last = -1
    for i in np.flatnonzero(entry & ok):
        if i < start or i <= last or i + 2 >= n: continue
        e = i + 1; px = o[e]; j = e; peak = px; half = False; r1 = 0.0
        while j < n - 1:
            peak = max(peak, c[j])
            if tp and not half and h[j] >= px * (1 + tp): r1 = max(px * (1 + tp), o[j]) / px - 1; half = True
            if half and half_trail and (c[j] <= peak * (1 - half_trail) or c[j] <= px): break
            if trail and c[j] <= peak * (1 - trail): break
            if ex is not None and ex[j]: break
            if not half and stop and c[j] <= px * (1 - stop): break
            if j - e + 1 >= hold: break
            j += 1
        xp = o[j + 1] if j + 1 < n else c[j]
        r = (0.5 * r1 + 0.5 * (xp / px - 1) if half else xp / px - 1) - bt.COST
        if abs(r) < 10: out.append((dates[e], dates[min(j + 1, n - 1)], float(r), float(score[i])))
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
    val = bt.sma(c * v, 20)
    ok = (val >= bt.MIN_VALUE) & (c >= bt.MIN_PRICE)
    big = val >= 100e8                          # 대형·인기주: 20일 평균 거래대금 100억 이상
    ma20, ma60, ma120 = bt.sma(c, 20), bt.sma(c, 60), bt.sma(c, 120); m13 = bt.sma(c, 13)
    sd = pd.Series(c).rolling(20).std().to_numpy(); prev = np.concatenate([[np.nan], c[:-1]]); r = rsi(c, 14)
    s_ = pd.Series(c); macd = (s_.ewm(span=12, adjust=False).mean() - s_.ewm(span=26, adjust=False).mean()).to_numpy()
    sh = lambda x: np.concatenate([[False], x[:-1]])
    mr = np.array([(MR.get(x) or [None, None, np.nan])[2] if MR.get(x) else np.nan for x in dates], float)
    kup = np.array([(MR.get(x) or [np.nan])[0] if MR.get(x) else np.nan for x in dates], float)   # 코스피 200일선 위
    hi60 = pd.Series(h).rolling(60, min_periods=1).max().to_numpy(); hi120c = pd.Series(c).rolling(120, min_periods=1).max().to_numpy()
    mom = c / np.concatenate([np.full(120, np.nan), c[:-120]])        # 120일 상승률 (점수)
    out = {}
    with np.errstate(invalid="ignore", divide="ignore"):
        bull = (c > prev) & (c > o)
        up = (c > ma60) & (ma60 > np.concatenate([np.full(5, np.nan), ma60[:-5]])) & (macd > 0)
        # 1) 지금 앱: 수익 우선
        e14 = (c <= bt.sma(c, 14) * 0.92) & (c <= ma20 - 2 * sd); sec = (pd.Series(e14.astype(float)).shift(3).rolling(28).sum() >= 1).to_numpy()
        P = sh(e14 & (r <= 40)) & bull & sec & (mr <= -0.05) & (c <= hi60 * 0.75)
        out["① 지금 앱 수익 우선 (반등)"] = trades(o, h, c, dates, P, ok, start, c / hi60, tp=.04, half_trail=.05, stop=.15)
        # 2) 추세 눌림목: 상승 추세 대형주가 Envelope 중심(13일선)까지 눌렸다 양봉 → 고점 대비 −15% 또는 60일선 이탈 시 매도
        pull = up & big & sh(c <= m13 * 1.01) & bull & (c > m13)
        out["② 추세 눌림목 · 대형주 · 추적 −15%/60일선"] = trades(o, h, c, dates, pull, ok, start, -mom, ex=c < ma60, trail=.15, stop=.10, hold=250)
        out["③ 추세 눌림목 · 대형주 · 추적 −10%"] = trades(o, h, c, dates, pull, ok, start, -mom, trail=.10, stop=.08, hold=250)
        # 4) 신고가 돌파: 120일 종가 신고가 + 거래량 2배 + 대형주 → 추적 −15%
        brk = big & (c >= hi120c) & (v >= 2 * bt.sma(v, 20)) & bull & up
        out["④ 120일 신고가 돌파 · 대형주 · 추적 −15%"] = trades(o, h, c, dates, brk, ok, start, -mom, trail=.15, stop=.10, hold=250)
        out["⑤ 신고가 돌파 · 대형주 · 코스피 200일선 위만"] = trades(o, h, c, dates, brk & (kup == 1), ok, start, -mom, trail=.15, stop=.10, hold=250)
        out["⑥ 추세 눌림목 · 대형주 · 코스피 200일선 위만"] = trades(o, h, c, dates, pull & (kup == 1), ok, start, -mom, ex=c < ma60, trail=.15, stop=.10, hold=250)
        # 7) 반등 매매를 대형주로만
        out["⑦ 반등 (14일 −8% 두 번째 바닥) · 대형주만 · 검정선"] = trades(o, h, c, dates, sh(e14) & bull & sec & big, ok, start, c / hi60, ex=c >= np.nan_to_num(bt.sma(c, 14), nan=1e18))
        # 8) 강한 종목 모멘텀: 120일 상승률 상위 + 상승 추세 + 대형주, 매달 첫 거래일 진입
        first = np.concatenate([[False], d.index.month.to_numpy()[1:] != d.index.month.to_numpy()[:-1]])
        out["⑧ 매달 강한 대형주(120일 +30%↑) · 추적 −15%"] = trades(o, h, c, dates, first & big & up & (mom >= 1.3), ok, start, -mom, trail=.15, stop=.10, hold=250)
    return out

def main():
    with ThreadPoolExecutor(8) as ex: data = list(ex.map(bt.download, bt.universe()))
    allt = {}
    with ProcessPoolExecutor() as ex:
        for res in ex.map(analyze, data, chunksize=20):
            for k, v in res.items(): allt.setdefault(k, []).extend(v)
    L = ["| 공식 | 동시 보유 | 10년 뒤 원금 | 연평균(전체) | 연평균(2021~) | 최대 낙폭 | 매매 수 | 산 거래 평균 |", "|" + "---|" * 8]
    res = {}
    for k, tr in allt.items():
        if not tr: continue
        for K in (5, 10):
            s = run(tr, K); res[f"{k}|{K}"] = s
            L.append(f"| {k} | {K}종목 | {s['final']}배 | {s['cagr']}% | {s['cagr21']}% | {s['mdd']}% | {s['trades']:,} | {s['avg_taken']}% |")
    L += ["", "## 해마다 (동시 5종목)", "| 공식 | " + " | ".join(str(y) for y in range(2016, 2027)) + " |", "|" + "---|" * 12]
    for k in allt:
        if f"{k}|5" in res:
            y = res[f"{k}|5"]["yearly"]; L.append(f"| {k} | " + " | ".join(f"{y.get(str(t), '-')}%" for t in range(2016, 2027)) + " |")
    bt.OUT.mkdir(exist_ok=True); (bt.OUT / "portfolio2_report.md").write_text("\n".join(L), encoding="utf-8")
    (bt.OUT / "portfolio2_summary.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8"); print("\n".join(L))

if __name__ == "__main__": main()
