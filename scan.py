"""
매일 장 마감 후 코스피·코스닥 전 종목 스캔 → docs/scan.json (앱의 '종목 발굴' 탭이 읽음)

목록
  buy    : 빨강선(Envelope 13, −8%)·볼린저 하단 이탈 후 두 번째 바닥 양봉 반등 = 매수 신호
  near   : 빨강선 이탈 중(매수 대기) 또는 빨강선 위 3% 이내
  sell   : 파랑선(+8%) 위 = 매도 신호
  gap    : 위쪽에 아직 안 메운 하락갭이 있는 종목 (갭 메움 목표가 위) - 하락추세 제외
하락추세 판정은 TREND_FILTER 로 선택 (백테스트 결과로 결정)

  python scan.py           # 실제 (GitHub Actions)
  python scan.py --demo    # 가상 데이터
"""
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "backtest"))
import backtest as bt  # noqa: E402

KST = timezone(timedelta(hours=9))
OUT = ROOT / "docs" / "scan.json"
ENV_N, ENV_DN, ENV_UP, STOP = 14, 0.08, 0.08, 0.10   # Envelope 14일 · 상단 +8% · 하단 −8%
BUY_NEAR = 0.01         # 하단 위 1% 이내 = 하단 근처 (매수)
NEAR_PCT = 0.03          # 빨강선 위 3% 이내 = 감시
BB_N, BB_K = 20, 2       # 볼린저 밴드 (기간 20일, 표준편차 2배)


def bb_reach(c, k):
    """내일 종가가 P일 때 볼린저(중심 + k·표준편차)에 닿는 가격 (이분법)"""
    w = list(c[-(BB_N - 1):])
    def f(P):
        a = np.array(w + [P]); return P - (a.mean() + k * a.std(ddof=1))
    lo, hi = min(w) * 0.3, max(w) * 2
    for _ in range(60):
        md = (lo + hi) / 2
        if (f(md) > 0) == (f(hi) > 0): hi = md
        else: lo = md
    return (lo + hi) / 2
GAP_MIN, GAP_LOOK, GAP_RANGE = 0.02, 120, 0.15
# 하락추세 = 52주 최저가 대비 15% 이내 (신저가권). 백테스트에서 승률을 가장 덜 깎은 기준
TREND_FILTER = "notlow"


def rsi_arr(c, n=14):
    out = np.full(len(c), np.nan); d = np.diff(c)
    if len(d) < n: return out
    up, dn = np.where(d > 0, d, 0.0), np.where(d < 0, -d, 0.0); au, ad = up[:n].mean(), dn[:n].mean()
    out[n] = 100 if ad == 0 else 100 - 100 / (1 + au / ad)
    for k in range(n, len(d)):
        au = (au * (n - 1) + up[k]) / n; ad = (ad * (n - 1) + dn[k]) / n
        out[k + 1] = 100 if ad == 0 else 100 - 100 / (1 + au / ad)
    return out


def down_arr(c):
    """하락 구간: 종가 < 60일선 · 60일선 하락 · MACD(12,26) < 0"""
    m60 = sma(c, 60); s = pd.Series(c); macd = (s.ewm(span=12, adjust=False).mean() - s.ewm(span=26, adjust=False).mean()).to_numpy()
    with np.errstate(invalid="ignore"):
        return (c < m60) & (m60 < np.concatenate([[np.nan], m60[:-1]])) & (macd < 0)


def rsi14(c, n=14):
    d = np.diff(c); up = np.where(d > 0, d, 0.0); dn = np.where(d < 0, -d, 0.0)
    if len(d) < n: return 50.0
    au, ad = up[:n].mean(), dn[:n].mean()
    for k in range(n, len(d)):
        au = (au * (n - 1) + up[k]) / n; ad = (ad * (n - 1) + dn[k]) / n
    return 100.0 if ad == 0 else 100 - 100 / (1 + au / ad)


def sma(x, n):
    return pd.Series(x).rolling(n).mean().to_numpy()


def is_downtrend(c, i):
    lo252 = np.min(c[max(0, i - 251):i + 1])
    lo20prev = np.min(c[max(0, i - 20):i]) if i >= 20 else -1
    if TREND_FILTER == "notlow":
        return c[i] <= lo252 * 1.15
    if TREND_FILTER == "ma120up":
        m = sma(c, 120)
        return not (m[i] > m[i - 5])
    if TREND_FILTER == "nolow20":
        return c[i] <= lo20prev
    return False


def open_gaps(h, l, c):
    """아직 안 메운 하락갭(현재가 위) / 상승갭(현재가 아래), 최근 GAP_LOOK일"""
    n = len(c)
    above, below = [], []
    for k in range(max(1, n - GAP_LOOK), n):
        if (l[k - 1] - h[k]) / l[k - 1] >= GAP_MIN:
            top, bot = l[k - 1], h[k]
            if h[k:].max() < top:
                above.append({"k": k, "top": top, "bottom": max(bot, h[k + 1:].max() if k + 1 < n else bot)})
        elif (l[k] - h[k - 1]) / h[k - 1] >= GAP_MIN:
            bot, top = h[k - 1], l[k]
            if l[k:].min() > bot:
                below.append({"k": k, "top": min(top, l[k + 1:].min() if k + 1 < n else top), "bottom": bot})
    return above, below


def tf_signal(d, rule):
    """주봉(W)·월봉(M)에 같은 Envelope 규칙 적용 → 현재 상태"""
    r = d.resample(rule).agg({"Open": "first", "High": "max", "Low": "min", "Close": "last"}).dropna()
    if len(r) < 36:
        return None
    o, c = r["Open"].to_numpy(float), r["Close"].to_numpy(float)
    m = sma(c, ENV_N); ma = sma(c, 20); sd = pd.Series(c).rolling(20).std().to_numpy()
    lo, up, bbl = m * (1 - ENV_DN), m * (1 + ENV_UP), ma - 2 * sd
    eb = (c <= lo) & (c <= bbl)
    i = len(c) - 1
    bounce = bool(eb[i - 1] and c[i] > c[i - 1] and c[i] > o[i] and eb[max(0, i - 30):i - 2].any())
    k = "sell" if c[i] >= up[i] else "buy" if bounce else "wait" if eb[i] else "near"
    return {"k": k, "dist": round((c[i] / lo[i] - 1) * 100, 1), "lower": round(lo[i]), "mid": round(m[i]), "upper": round(up[i])}


# 매매 방식 3가지 (backtest/optimize.py 검증, 2021~ 검증 기간 기준)
#  p 수익 우선: 14·−8% + 볼린저 하단 · 두 번째 바닥 반등(이탈일 RSI≤40) · 코스피 20일 −5% 이상 급락 중 · 60일 고점 대비 −25% 이상 하락 → +4% 지정가 매도 · 손절 −15%
#  s 신호 우선: 10·−10% + 볼린저 하단 · 첫 반등도 매수 → 10일선 매도
#  o 기존     : 13·−8% + 볼린저 하단 · 두 번째 바닥 반등 → 파랑선(+8%) 매도
MODES = {"p": dict(n=14, dn=0.08, up=0.08, sec=True, exit="tp", tp=0.04, trail=0.05, stop=0.15, rsi=40, mkt=True, dd=True),   # ½ +4% 지정가 · ½ 고점 −5% · 본전 손절 · 손절 −15% (split4_report ④)
         "s": dict(n=10, dn=0.10, up=0.08, sec=False, exit="mid", mkt=False, dd=False),
         "o": dict(n=14, dn=0.08, up=0.08, sec=True, exit="up", mkt=False, dd=False),
         # u 내 공식: 종가 < 하단(14·−8%) · RSI(14) ≤ 40 · 하락 구간 아님 → 매수 / 종가 > 상단 · RSI ≥ 70 → 매도
         "u": dict(n=14, dn=0.08, up=0.08, sec=False, exit="rsi", mkt=False, dd=False, rule="u")}
MR = {}   # 코스피 20일 수익률 {YYYY-MM-DD: r20}


def mode_state(o, h, c, dates, cfg):
    """한 방식의 현재 상태: buy(오늘 신호) / sell(신호로 산 뒤 오늘 매도 조건) / hold(보유 구간) / wait(이탈 중) / near / None"""
    n = len(c); m = sma(c, cfg["n"]); ma = sma(c, 20); sd = pd.Series(c).rolling(20).std().to_numpy()
    lo, up = m * (1 - cfg["dn"]), m * (1 + cfg["up"])
    with np.errstate(invalid="ignore"):
        eb = (c <= lo) & (c <= ma - 2 * sd)
        prevc = np.concatenate([[np.nan], c[:-1]])
        ent = np.concatenate([[False], eb[:-1]]) & (c > prevc) & (c > o)
        if cfg.get("rule") == "u":
            r = rsi_arr(c); dn_ = down_arr(c)
            ent = (c < lo) & (r <= 40) & ~dn_
            eb = c < lo
        if cfg["sec"]:
            ent &= (pd.Series(eb.astype(float)).shift(3).rolling(28).sum() >= 1).to_numpy()
        if cfg.get("rsi"):
            ent &= np.concatenate([[False], (rsi_arr(c) <= cfg["rsi"])[:-1]])
        if cfg["mkt"]:
            mr = np.array([MR.get(str(x.date()), np.nan) for x in dates], float)
            ent &= mr <= -0.05
        if cfg["dd"]:
            ent &= c <= pd.Series(h).rolling(60, min_periods=1).max().to_numpy() * 0.75
        ex = (c >= np.nan_to_num(m, nan=1e18)) if cfg["exit"] == "mid" else ((c > np.nan_to_num(up, nan=1e18)) & (rsi_arr(c) >= 70)) if cfg["exit"] == "rsi" else (c >= np.nan_to_num(up, nan=1e18))
    tp, sl, tr = cfg.get("tp", 0), cfg.get("stop", STOP), cfg.get("trail", 0)
    i, last, state = max(n - 200, 30), n - 1, None
    while i <= last:
        if not ent[i]: i += 1; continue
        if i == last: state = ("buy", None); break
        e = i + 1; px = o[e]; j = e; half = False; hj = -1; peak = px
        while j <= last:
            peak = max(peak, h[j])
            if tp and not half and h[j] >= px * (1 + tp):
                if not tr: break
                half, hj = True, j
            if half and (c[j] <= peak * (1 - tr) or c[j] <= px): break
            if (not tp and ex[j]) or (not half and c[j] <= px * (1 - sl)) or j - e + 1 >= 60: break
            j += 1
        if j > last:
            state = ("sell" if half and hj == last else "hold", (px, last - e + 1, half)); break   # 오늘 1차(½) 매도면 sell
        if j == last: state = ("sell", (px, last - e + 1, half)); break
        i = j + 1
    dist = (c[last] / lo[last] - 1) * 100
    k = state[0] if state else ("wait" if eb[last] else "near" if dist <= NEAR_PCT * 100 else None)
    r = {"k": k, "dist": round(float(dist), 1), "lo": round(lo[last]), "mid": round(m[last]), "up": round(up[last])}
    if state and state[1]:
        r["px"], r["held"] = round(state[1][0]), int(state[1][1])
        if len(state[1]) > 2 and state[1][2]: r["half"] = True
    return r


def live_base(c, eb, dates, today):
    k = len(c) - 1
    if today and str(dates[k].date()) == today:
        k -= 1                                  # 장중 스캔: 오늘(미완성) 봉 제외
    if k < 30:
        return None
    return {"c19": [round(x) for x in c[k - 18:k + 1]],   # 오늘 직전 19일 종가
            "pc": round(c[k]),                            # 전일 종가
            "peb": bool(eb[k]),                           # 전일 매수선·볼린저 하단 이탈
            "eb2": bool(eb[max(0, k - 29):k - 1].any())}  # 오늘 반등 시 '두 번째 바닥' 조건 (3~30일 전 이탈)


def scan_one(code, name, market, d, today=None):
    if d is None or len(d) < 260:
        return None
    o, h, l, c, v = (d[k].to_numpy(float) for k in ("Open", "High", "Low", "Close", "Volume"))
    i = len(c) - 1
    if np.mean((c * v)[-20:]) < bt.MIN_VALUE or c[i] < bt.MIN_PRICE:
        return None
    m13 = sma(c, ENV_N); ma20 = sma(c, 20)
    sd20 = pd.Series(c).rolling(20).std().to_numpy()
    lower, upper, bbl = m13 * (1 - ENV_DN), m13 * (1 + ENV_UP), ma20 - 2 * sd20
    bbu = ma20 + 2 * sd20
    eb = (c <= lower) & (c <= bbl)     # 빨강선 + 볼린저 하단 동시 이탈 (매수 대기)
    # 고점 매도 신호 (앱과 같은 규칙): 최근 5일 안에 고가≥매도선(보라) 또는 종가≥볼린저 상단 → 오늘 음봉 + 전일 대비 하락
    bbu = ma20 + 2 * sd20
    hot = (h >= upper) | (c >= bbu)
    peaks, armed = [], True
    for k in range(max(ENV_N, 21), len(c)):
        if armed and hot[max(0, k - 5):k + 1].any() and c[k] < c[k - 1] and c[k] < o[k]:
            peaks.append(k); armed = False
        elif not armed and c[k] < m13[k]:
            armed = True
    peak_today = bool(peaks and peaks[-1] == i)
    over = bool(c[i] >= upper[i])        # Envelope 상단(파랑) 위 = 매도 신호
    down = is_downtrend(c, i)
    signal_today = bool(eb[i])
    # 두 번째 바닥만 매수 (백테스트 tune_report: 승률 63.3%, 평균 +1.69%) — 반등일 기준 3~30거래일 전에 이탈 이력
    earlier = bool(eb[max(0, i - 30):i - 2].any())
    first_bounce = bool(eb[i - 1] and c[i] > c[i - 1] and c[i] > o[i])
    bounce_today = first_bounce and earlier
    eb2 = bool(eb[max(0, i - 29):i - 1].any())   # 내일 반등할 경우의 '이전 이탈 이력' (장중 감시용)
    dist_lower = (c[i] / lower[i] - 1) * 100   # Envelope 하단까지 거리
    above, below = open_gaps(h, l, c)
    above = [g for g in above if g["bottom"] > c[i] and g["bottom"] <= c[i] * (1 + GAP_RANGE)]
    dates = d.index
    gap_up = None
    if above:
        g = min(above, key=lambda g: g["bottom"])
        gap_up = {"date": str(dates[g["k"]].date()), "bottom": round(g["bottom"]), "top": round(g["top"]),
                  "dist": round((g["bottom"] / c[i] - 1) * 100, 1)}
    gap_dn = None
    below = [g for g in below if g["top"] < c[i]]
    if below:
        g = max(below, key=lambda g: g["top"])
        gap_dn = {"date": str(dates[g["k"]].date()), "bottom": round(g["bottom"]), "top": round(g["top"]),
                  "dist": round((g["top"] / c[i] - 1) * 100, 1)}

    # 방식별 현재 상태
    md = {k: mode_state(o, h, c, dates, cfg) for k, cfg in MODES.items()}
    ks = [x["k"] for x in md.values()]
    # 하락추세 종목도 담고 down 표시만 함 → 앱에서 '하락추세 제외' 켜고 끄기
    lists = []
    if "sell" in ks:
        lists.append("sell")
    if "buy" in ks:
        lists.append("buy")
    elif any(k in ("wait", "near", "hold") for k in ks):
        lists.append("near")
    # 장중 실시간 계산용: 오늘 장 직전까지 종가 55일 + 60일 고가
    kk = len(c) - 1 if not (today and str(dates[-1].date()) == today) else len(c) - 2
    near_any = min(x["dist"] for x in md.values()) <= 15
    if gap_up:
        lists.append("gap")
    # 조건 검색용으로 유동성 있는 전 종목을 담음 (lists 가 비어 있어도 포함)
    return {
        "code": code, "name": name, "market": market, "lists": lists, "down": bool(down),
        "price": round(c[i]), "change": round((c[i] / c[i - 1] - 1) * 100, 2),
        "lower": round(lower[i]), "mid": round(m13[i]), "upper": round(upper[i]), "bb": round(bbl[i]), "bbu": round(bbu[i]), "bbm": round(ma20[i]),
        "distLower": round(dist_lower, 1), "signal": signal_today, "bounce": bounce_today,
        "peak": peak_today, "over": over, "eb2": eb2, "firstBounce": first_bounce and not earlier,
        "stop": round(c[i] * (1 - STOP)), "toMid": round((m13[i] / c[i] - 1) * 100, 1),
        "gapUp": gap_up, "gapDown": gap_dn,
        "open": round(o[i]),
        "vol20": round(float(np.mean(v[-21:-1]))),
        "rsi": round(float(rsi14(c)), 1),               # RSI(14) — 40 이하 매수 후보 · 70 이상 매도 후보   # 최근 20일 평균 거래량 (수급 급증 감지 기준)
        # 내일 선매수·선매도 지정가 (오늘 종가까지로 계산, backtest/limit.py 와 같은 수식)
        "preBuy": round(min((1 - ENV_DN) * c[-(ENV_N - 1):].sum() / (ENV_N - (1 - ENV_DN)), bbl[i])),
        "preMid": round(c[-(ENV_N - 1):].sum() / (ENV_N - 1)),
        "preUp": round((1 + ENV_UP) * c[-(ENV_N - 1):].sum() / (ENV_N - (1 + ENV_UP))),
        # 장중 자동 감시용: 최근 19일 종가 (오늘 현재가를 더해 Envelope·볼린저를 다시 계산)
        "c19": [round(x) for x in c[-19:]] if lists else None,
        # 실시간 조건검색용 기준값: '오늘 장' 직전까지의 데이터 (장중 스캔이면 오늘 봉을 뺌)
        "base": live_base(c, eb, dates, today),
        # 중기(주봉)·장기(월봉) 신호 — 같은 설정값(14일·±8%)
        "w": tf_signal(d, "W-FRI"),
        "m": tf_signal(d, "ME"),
        "md": md,
        "cx": [round(x) for x in c[max(0, kk - 129):kk + 1]] if (lists or near_any or over) else None,   # 60일선·MACD 계산용 130일
        "dn": bool(down_arr(c)[-1]),                     # 하락 구간 (더 떨어질 가능성 큼)
        "hi60": round(float(h[max(0, kk - 59):kk + 1].max())),
        "pc": round(c[kk]),
        "ph": round(h[kk]), "pl": round(l[kk]),          # 전일 고가·저가 (오늘 갭상승·갭하락 판단)
        "gapToday": ("up" if o[i] > h[i - 1] else "down" if o[i] < l[i - 1] else None) if not (today and str(dates[-1].date()) == today) else None,
    }


def main():
    demo = "--demo" in sys.argv
    t0 = time.time()
    if demo:
        data = [(c, n, "KOSPI", d) for c, n, d in bt.demo_data(60)]
    else:
        import FinanceDataReader as fdr
        lst = fdr.StockListing("KRX")
        col = "Code" if "Code" in lst.columns else "Symbol"
        lst = lst[lst["Market"].astype(str).str.startswith(("KOSPI", "KOSDAQ"))]
        lst = lst[~lst["Name"].astype(str).str.contains("스팩|제\\d+호") & lst[col].astype(str).str.endswith("0")]
        mk = {str(r[col]).zfill(6): ("KOSDAQ" if str(r["Market"]).startswith("KOSDAQ") else "KOSPI", r["Name"]) for _, r in lst.iterrows()}
        bt.START_DATA = (datetime.now(KST) - timedelta(days=2300)).strftime("%Y-%m-%d")   # 월봉 신호용 약 6년
        try:
            ks = fdr.DataReader("KS11", bt.START_DATA)["Close"]
            MR.update({str(dt.date()): float(v) for dt, v in (ks / ks.shift(20) - 1).dropna().items()})
        except Exception as e:
            print("코스피 지수 실패", e)
        with ThreadPoolExecutor(8) as ex:
            got = list(ex.map(bt.download, [(k, v[1]) for k, v in mk.items()]))
        data = [(c, n, mk[c][0], d) for c, n, d in got]
    rows, scanned = [], 0
    last_dates = [str(d.index[-1].date()) for _, _, _, d in data if d is not None and len(d)]
    data_date = max(set(last_dates), key=last_dates.count) if last_dates else ""   # 대부분 종목의 마지막 봉 날짜
    now = datetime.now(KST)
    intraday = data_date == now.strftime("%Y-%m-%d") and now.strftime("%H%M") < "1535"
    halted = 0
    for code, name, market, d in data:
        # 거래정지 종목 제외: 마지막 봉이 다른 종목보다 오래됐거나, 최근 5일 거래량이 0
        if d is not None and len(d) and (str(d.index[-1].date()) < data_date or float(d["Volume"].iloc[-5:].sum()) == 0):
            halted += 1
            continue
        try:
            r = scan_one(code, name, market, d, data_date if intraday else None)
            scanned += d is not None
            if r:
                rows.append(r)
        except Exception as e:  # 한 종목 오류로 전체가 멈추지 않게
            print("skip", code, e)
    counts = {k: sum(k in r["lists"] for r in rows) for k in ("buy", "near", "gap", "sell")}
    counts["halted"] = halted
    out = {"updated": datetime.now(KST).strftime("%Y-%m-%d %H:%M"), "dataDate": data_date, "intraday": intraday, "scanned": scanned, "demo": demo,
           "trendFilter": TREND_FILTER, "counts": counts, "stocks": rows,
           "mkt": {"r20": round(MR[max(MR)], 4) if MR else None, "date": max(MR) if MR else None},
           "kospi": {k.replace("-", ""): round(v, 4) for k, v in sorted(MR.items())[-400:]},
           "modeCounts": {m: {k: sum(1 for r in rows if r["md"][m]["k"] == k) for k in ("buy", "sell", "hold", "wait", "near")} for m in MODES},
           # 전 종목 10년 백테스트 (results/filters_report.md)
           "stats": {"env_win": 49.1, "env_avg": 2.56, "bb_win": 46.2, "bb_avg": 1.22, "bounce_win": 63.2, "bounce_avg": 1.43, "gapfill_20d": 62.7, "gapfill_60d": 76.5}}
    OUT.parent.mkdir(exist_ok=True)
    OUT.write_text(json.dumps(out, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    print(f"스캔 {scanned}종목 (조건검색 대상 {len(rows)}) → 매도 {counts['sell']} · 매수 {counts['buy']} · 근접 {counts['near']} · 갭 {counts['gap']} ({time.time()-t0:.0f}s)")


if __name__ == "__main__":
    main()
