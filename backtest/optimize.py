"""더 좋은 조합 찾기 (전 종목 10년) — 과적합 방지: 2016~2020(학습)으로 고르고 2021~(검증)으로 확인
기준(현재 앱): Envelope 13·−8% + 볼린저(20,2) 하단 동시 이탈 → 두 번째 바닥 양봉 반등 매수, 손절 −10%, 60일
1단계: Envelope 기간·폭, 볼린저 배수, 두 번째 바닥 여부
2단계: 보조지표 필터 (RSI·MFI·거래량·캔들·시장 추세·이격 등)
3단계: 매도 방식 (중심선·볼린저 상단·분할·추적 손절·손절폭·보유기간)
4단계: 좋은 필터 조합"""
import json, sys, itertools
from concurrent.futures import ThreadPoolExecutor, ProcessPoolExecutor
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent))
import backtest as bt

MKT = None  # 코스피 지수 (프로세스마다 로드)


def rsi(c, n):
    d = np.diff(c, prepend=c[0]); up = np.where(d > 0, d, 0.0); dn = np.where(d < 0, -d, 0.0)
    au = pd.Series(up).ewm(alpha=1 / n, adjust=False).mean().to_numpy(); ad = pd.Series(dn).ewm(alpha=1 / n, adjust=False).mean().to_numpy()
    return 100 - 100 / (1 + au / np.maximum(ad, 1e-12))


def mfi(h, l, c, v, n=14):
    tp = (h + l + c) / 3; mf = tp * v; d = np.diff(tp, prepend=tp[0])
    pos = pd.Series(np.where(d > 0, mf, 0.0)).rolling(n).sum().to_numpy(); neg = pd.Series(np.where(d < 0, mf, 0.0)).rolling(n).sum().to_numpy()
    return 100 - 100 / (1 + pos / np.maximum(neg, 1e-12))


def fsim(o, c, entry, ok, years, start, exit1, stop=0.10, hold=60, exit2=None, trail=None, mid=None):
    """빠른 시뮬레이션. exit2 있으면 ½ exit1 + ½ exit2 분할. trail: 중심선 도달 후 고점 대비 trail 하락 시 매도"""
    n = len(c); out = []; last = -1
    for i in np.flatnonzero(entry & ok):
        if i < start or i <= last or i + 2 >= n: continue
        e = i + 1; px = o[e]; end = min(n - 1, e + hold) ; r1 = None; j = e; peak = c[e]; armed = False
        while j < end:
            cj = c[j]; peak = max(peak, cj)
            if stop and cj <= px * (1 - stop): break
            if trail is not None:
                if not armed and cj >= mid[j]: armed = True
                if armed and (cj <= peak * (1 - trail) or exit1[j]): break
            elif exit2 is not None:
                if r1 is None and exit1[j]: r1 = o[j + 1] / px - 1
                if r1 is not None and exit2[j]: break
            elif exit1[j]: break
            j += 1
        xp = o[j + 1] if j + 1 < n else c[j]
        r2 = xp / px - 1
        r = (0.5 * (r1 if r1 is not None else r2) + 0.5 * r2 if exit2 is not None else r2) - bt.COST
        if abs(r) < 5: out.append((int(years[e]), r, j + 1 - e))
        last = j
    return out


def analyze(args):
    global MKT
    code, name, d = args
    if d is None or len(d) < 400: return {}
    if MKT is None:
        try: MKT = json.load(open(bt.OUT / "_kospi.json"))
        except Exception: MKT = {}
    o, h, l, c, v = (d[k].to_numpy(float) for k in ("Open", "High", "Low", "Close", "Volume"))
    years = d.index.year.to_numpy(); n = len(c)
    start = int(np.searchsorted(d.index.values, np.datetime64(bt.START_TRADE)))
    if start >= n - 30: return {}
    ok = (bt.sma(c * v, 20) >= bt.MIN_VALUE) & (c >= bt.MIN_PRICE)
    dates = d.index.strftime("%Y%m%d")
    mk = np.array([MKT.get(x, [np.nan, np.nan, np.nan])[0] for x in dates], float)  # 코스피 > 200일선 (1/0)
    mk60 = np.array([MKT.get(x, [np.nan, np.nan, np.nan])[1] for x in dates], float)
    mkr = np.array([MKT.get(x, [np.nan, np.nan, np.nan])[2] for x in dates], float)  # 코스피 20일 수익률
    prevc = np.concatenate([[np.nan], c[:-1]]); prevh = np.concatenate([[np.nan], h[:-1]])
    sh = lambda x: np.concatenate([[False], x[:-1]])
    ma20 = bt.sma(c, 20); sd20 = pd.Series(c).rolling(20).std().to_numpy()
    MA = {k: bt.sma(c, k) for k in (10, 13, 20)}
    r14, r2, mf = rsi(c, 14), rsi(c, 2), mfi(h, l, c, v)
    v20 = bt.sma(v, 20); ma200 = bt.sma(c, 200); ma60 = bt.sma(c, 60)
    hi60 = pd.Series(h).rolling(60).max().to_numpy()
    rng = np.maximum(h - l, 1e-9); lower_shadow = (np.minimum(o, c) - l) / rng
    bull = (c > prevc) & (c > o)
    out = {}
    with np.errstate(invalid="ignore", divide="ignore"):
        def second(eb): return (pd.Series(eb.astype(float)).shift(3).rolling(28).sum() >= 1).to_numpy()
        def entry_of(nn, dn, k, sec=True):
            eb = (c <= MA[nn] * (1 - dn)) & (c <= ma20 - k * sd20) if k else (c <= MA[nn] * (1 - dn))
            en = sh(eb) & bull
            return (en & second(eb)) if sec else en, eb
        X13 = c >= np.nan_to_num(MA[13], nan=1e18)
        # 1단계: 기본 파라미터
        for nn, dn, k, sec in itertools.product((10, 13, 20), (0.06, 0.07, 0.08, 0.09, 0.10), (0, 1.5, 2.0, 2.5), (True, False)):
            en, _ = entry_of(nn, dn, k, sec)
            out[f"S1|n{nn}|d{int(dn*100)}|k{k}|{'2nd' if sec else '1st'}"] = fsim(o, c, en, ok, years, start, c >= np.nan_to_num(MA[nn], nan=1e18))
        # 2단계: 필터 (기준 = 13·−8%·볼린저2·두 번째 바닥)
        base, eb = entry_of(13, 0.08, 2.0)
        ebp = sh(eb)  # 이탈한 날 (반등 전날)
        F = {
            "none": np.ones(n, bool),
            "rsi14<30(이탈일)": sh(r14 < 30), "rsi14<25": sh(r14 < 25), "rsi2<10": sh(r2 < 10), "rsi2<5": sh(r2 < 5),
            "mfi<20": sh(mf < 20), "mfi<30": sh(mf < 30),
            "반등 거래량≥1.5배": v >= 1.5 * v20, "반등 거래량≥1배": v >= v20, "반등 거래량<1배": v < v20,
            "강한 반등(전일 고가 돌파)": c > prevh, "반등폭≥2%": c >= prevc * 1.02,
            "이탈일 아래꼬리≥40%": sh(lower_shadow >= 0.4),
            "이탈 깊이 ≥ −12%": sh(c <= MA[13] * 0.88),
            "60일 고점 대비 −25% 이상 하락": c <= hi60 * 0.75, "60일 고점 대비 −25% 이내": c > hi60 * 0.75,
            "코스피 200일선 위": mk == 1, "코스피 200일선 아래": mk == 0, "코스피 60일선 위": mk60 == 1,
            "코스피 20일 −5% 이상 급락 중": mkr <= -0.05, "코스피 20일 −5% 이내": mkr > -0.05,
            "종목 200일선 위": c > ma200, "종목 60일선 위": c > ma60,
        }
        for fk, fm in F.items():
            out[f"S2|{fk}"] = fsim(o, c, base & fm, ok, years, start, X13)
        # 3단계: 매도 방식
        X20 = c >= np.nan_to_num(ma20, nan=1e18); XBB = c >= np.nan_to_num(ma20 + 2 * sd20, nan=1e18); XUP = c >= np.nan_to_num(MA[13] * 1.08, nan=1e18)
        XR = r14 >= 70; XR2 = r2 >= 90
        E = {
            "13일선": dict(exit1=X13), "20일선": dict(exit1=X20), "볼린저 상단": dict(exit1=XBB), "파랑선": dict(exit1=XUP),
            "RSI2≥90": dict(exit1=XR2), "RSI14≥70": dict(exit1=XR),
            "½13일선+½파랑선": dict(exit1=X13, exit2=XUP), "½13일선+½볼린저상단": dict(exit1=X13, exit2=XBB),
            "13일선 도달 후 추적 5%": dict(exit1=XBB, trail=0.05, mid=MA[13]), "13일선 도달 후 추적 8%": dict(exit1=XBB, trail=0.08, mid=MA[13]),
            "13일선, 손절 7%": dict(exit1=X13, stop=0.07), "13일선, 손절 15%": dict(exit1=X13, stop=0.15), "13일선, 손절 없음": dict(exit1=X13, stop=0),
            "13일선, 최대 10일": dict(exit1=X13, hold=10), "13일선, 최대 20일": dict(exit1=X13, hold=20),
        }
        for xk, kw in E.items():
            out[f"S3|{xk}"] = fsim(o, c, base, ok, years, start, **kw)
        # 4단계: 필터 2개 조합 (자주 쓰는 후보)
        cand = ["rsi2<10", "mfi<30", "반등 거래량≥1배", "강한 반등(전일 고가 돌파)", "이탈일 아래꼬리≥40%", "코스피 200일선 위", "코스피 20일 −5% 이상 급락 중", "60일 고점 대비 −25% 이상 하락", "rsi14<30(이탈일)"]
        for a, b in itertools.combinations(cand, 2):
            out[f"S4|{a} + {b}"] = fsim(o, c, base & F[a] & F[b], ok, years, start, X13)
    return out


def st(tr):
    if not tr: return None
    r = np.array([t[1] for t in tr]); y = np.array([t[0] for t in tr]); hd = np.array([t[2] for t in tr])
    def part(m):
        x = r[m]
        if not len(x): return None
        w, ls = x[x > 0], x[x <= 0]
        return {"n": int(len(x)), "win": round(float((x > 0).mean() * 100), 1), "avg": round(float(x.mean() * 100), 2),
                "pf": round(float(w.sum() / -ls.sum()), 2) if ls.sum() < 0 else 99, "hold": round(float(hd[m].mean()), 1)}
    return {"all": part(np.ones(len(r), bool)), "train": part(y <= 2020), "test": part(y >= 2021),
            "worst": round(min(float((r[y == k] > 0).mean() * 100) for k in np.unique(y)), 1)}


def main():
    import FinanceDataReader as fdr
    k = fdr.DataReader("KS11", bt.START_DATA)["Close"]
    m200, m60, r20 = k.rolling(200).mean(), k.rolling(60).mean(), k / k.shift(20) - 1
    bt.OUT.mkdir(exist_ok=True)
    json.dump({d.strftime("%Y%m%d"): [float(k[d] > m200[d]) if not np.isnan(m200[d]) else None, float(k[d] > m60[d]) if not np.isnan(m60[d]) else None,
               float(r20[d]) if not np.isnan(r20[d]) else None] for d in k.index}, open(bt.OUT / "_kospi.json", "w"))
    with ThreadPoolExecutor(8) as ex:
        data = list(ex.map(bt.download, bt.universe()))
    allt = {}
    with ProcessPoolExecutor() as ex:
        for res in ex.map(analyze, data, chunksize=20):
            for key, v in res.items(): allt.setdefault(key, []).extend(v)
    res = {key: st(v) for key, v in allt.items() if v}
    days = 2700
    def row(key, s):
        a, t, e = s["all"], s["train"] or {}, s["test"] or {}
        return (f"| {key.split('|', 1)[1]} | {a['n'] / days:.1f} | {a['win']}% | {a['avg']}% | {a['pf']} | {a['hold']} | "
                f"{t.get('win', '-')}% / {t.get('avg', '-')}% | {e.get('win', '-')}% / {e.get('avg', '-')}% / PF {e.get('pf', '-')} | {s['worst']}% |")
    H = "| 조건 | 하루 신호 | 승률 | 평균 | PF | 보유일 | 학습 16~20 승률/평균 | 검증 21~ 승률/평균/PF | 최악해 |\n|" + "---|" * 9
    L = ["# 더 좋은 조합 찾기", "기준: 13·−8% + 볼린저(20,2) · 두 번째 바닥 반등 매수 · 13일선 매도 · 손절 −10% · 60일", ""]
    for stg, title, minn in (("S1", "1단계 기본 파라미터 (학습 PF 순, 상위 25)", 2000), ("S2", "2단계 보조지표 필터", 300), ("S3", "3단계 매도 방식", 300), ("S4", "4단계 필터 2개 조합 (학습 PF 순, 상위 20)", 300)):
        ks = [k for k in res if k.startswith(stg + "|") and res[k]["train"] and res[k]["all"]["n"] >= minn]
        ks.sort(key=lambda k: -res[k]["train"]["pf"])
        if stg in ("S1", "S4"): ks = ks[:25 if stg == "S1" else 20]
        L += [f"## {title}", H] + [row(k, res[k]) for k in ks] + [""]
    (bt.OUT / "optimize_report.md").write_text("\n".join(L), encoding="utf-8")
    (bt.OUT / "optimize_summary.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__": main()
