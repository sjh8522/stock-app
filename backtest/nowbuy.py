"""'지금 매수' (반짝임) 조건으로 샀을 때 승률: 반등일 장중(종가 근사) 매수 vs 다음 날 시가 매수
원본 설명: +4% 이후 더 오르는 종목 잡기: 분할 매도 비교 (수익 우선 매수, 전 종목 10년)
매수: 급락장 + 60일 고점 −25%↓ + 빨강선(14·−8%)·볼린저 하단 이탈(RSI≤40) → 두 번째 바닥 양봉 반등 → 다음 날 시가
공통: 손절 = 종가 ≤ 매수가 −15% → 다음 날 시가, 최대 60일
1차 매도(일부)가 체결되면 남은 물량 손절가를 매수가(본전)로 올림 (be=True)"""
import sys, json
from concurrent.futures import ThreadPoolExecutor, ProcessPoolExecutor
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent))
import backtest as bt
from optimize import rsi, st
MR = None

def sim(o, h, c, entry, ok, years, start, parts, stop=0.15, hold=60, be=True, lines=None, at='open'):
    """parts: [(비중, 종류, 값)] 종류: 'tp' 매수가 대비 +값 지정가 / 'line' lines[값] 종가 도달 → 다음 날 시가 / 'trail' 1차 체결 후 고점 대비 −값 종가 → 다음 날 시가 / 'end' 기간 끝까지"""
    n = len(c); out = []; last = -1
    for i in np.flatnonzero(entry & ok):
        if i < start or i <= last or i + 2 >= n: continue
        e = i + 1; px = o[e] if at == 'open' else c[i] if at == 'close' else h[i]; left = [list(p) for p in parts]; ret = 0.0; j = e; first = False; peak = px; sl = px * (1 - stop)
        while j < n - 1 and left:
            peak = max(peak, h[j]); done = []
            for k, (w, kind, val) in enumerate(left):
                if kind == "tp" and h[j] >= px * (1 + val):
                    ret += w * (max(px * (1 + val), o[j]) / px - 1); done.append(k); first = True
                elif kind == "line" and c[j] >= lines[val][j]:
                    ret += w * (o[j + 1] / px - 1); done.append(k)
                elif kind == "trail" and first and c[j] <= peak * (1 - val):
                    ret += w * (o[j + 1] / px - 1); done.append(k)
            left = [p for k, p in enumerate(left) if k not in done]
            if not left: break
            stp = px if (be and first) else sl
            if c[j] <= stp or j - e + 1 >= hold:
                w = sum(p[0] for p in left); ret += w * (o[j + 1] / px - 1); left = []; break
            j += 1
        if left: ret += sum(p[0] for p in left) * (c[j] / px - 1)
        r = ret - bt.COST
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
    with np.errstate(invalid="ignore"):
        e_ = (c < lo) & (r <= 40) & (c <= ma20 - 2 * sd)
        sec = (pd.Series(e_.astype(float)).shift(3).rolling(28).sum() >= 1).to_numpy()
        B = sh(e_) & (c > prev) & (c > o) & sec & (mr <= -0.05) & (c <= hi60 * 0.75)
        Ls = {"mid": np.nan_to_num(m, nan=1e18), "up": np.nan_to_num(m * 1.08, nan=1e18), "bb": np.nan_to_num(ma20 + 2 * sd, nan=1e18)}
        near6 = c <= lo * 1.06
        P = [(.5, "tp", .04), (.5, "trail", .05)]
        R = lambda E, at: sim(o, h, c, E, ok, years, start, P, lines=Ls, at=at)
        up = c / prev - 1; spike = h / o - 1; nearH = c >= h * 0.99
        G = B & near6
        return {
            "기준: 지금 매수(반짝임) 전체": R(G, "close"),
            "오늘 +3% 넘게 오른 종목 제외": R(G & (up <= .03), "close"),
            "오늘 +5% 넘게 오른 종목 제외": R(G & (up <= .05), "close"),
            "오늘 +7% 넘게 오른 종목 제외": R(G & (up <= .07), "close"),
            "시가 대비 +5% 넘게 튀고 고가 근처면 제외": R(G & ~((spike >= .05) & nearH), "close"),
            "+5% 넘게 올랐거나 고가 근처(1% 안)면 제외": R(G & (up <= .05) & ~nearH, "close"),
            "참고: 제외된 종목만 (+5% 넘게 오름)": R(G & (up > .05), "close"),
            "참고: 제외된 종목만 (고가 근처)": R(G & nearH, "close"),
        }

def main():
    with ThreadPoolExecutor(8) as ex: data = list(ex.map(bt.download, bt.universe()))
    allt = {}
    with ProcessPoolExecutor() as ex:
        for res in ex.map(analyze, data, chunksize=20):
            for k, v in res.items(): allt.setdefault(k, []).extend(v)
    res = {k: st(v) for k, v in allt.items() if v}
    L = ["| 매수 방식 | 승률 | 거래당 | PF | 보유일 | 검증 21~ 승률 / 거래당 / PF | 최악해 승률 |", "|" + "---|" * 7]
    for k, s in res.items():
        a, e = s["all"], s["test"]
        L.append(f"| {k} | {a['win']}% | {a['avg']}% | {a['pf']} | {a['hold']} | {e['win']}% / {e['avg']}% / {e['pf']} | {s['worst']}% |")
    bt.OUT.mkdir(exist_ok=True); (bt.OUT / "nowbuy_report.md").write_text("\n".join(L), encoding="utf-8"); print("\n".join(L))

if __name__ == "__main__": main()
