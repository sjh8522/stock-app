"""
한국 전 종목(코스피·코스닥) 전략 비교 백테스트

  python backtest/backtest.py            # 전 종목 (GitHub Actions)
  python backtest/backtest.py --demo     # 가상 데이터로 코드 점검
  python backtest/backtest.py --limit 50 # 일부 종목만

규칙 (모든 전략 공통)
  - 신호는 종가로 판단, 체결은 다음 날 시가
  - 왕복 거래비용 0.25% 차감 (수수료+세금+슬리피지 대략치)
  - 유동성 필터: 진입 시점 20일 평균 거래대금 5억 원 이상, 주가 1,000원 이상
  - 기간: 2016-01-01 이후 진입한 거래 (2015년은 지표 준비용)
"""
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor, ProcessPoolExecutor
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

START_DATA = "2014-06-01"
START_TRADE = "2016-01-01"
COST = 0.0025
MIN_VALUE = 5e8
MIN_PRICE = 1000
OUT = Path(__file__).resolve().parent.parent / "results"

STRATS = {
    "env_upper": "Envelope(13,8%) 하한 매수 → 상한 매도",
    "env_mid":   "Envelope(13,8%) 하한 매수 → 중심선 매도",
    "rsi2":      "RSI(2)<10 & 200일선 위 매수 → 5일선 위 매도",
    "bb":        "볼린저(20,2) 하단 매수 → 중심선 매도",
    "trend":     "트렌드 템플릿 매수 → 50일선 이탈/ATR×2 손절",
    "high52":    "52주 신고가 돌파 매수 → 50일선 이탈 매도",
    "gcross":    "골든크로스(20/60일) 매수 → 데드크로스 매도",
    "macd":      "MACD(12,26,9) 상향교차 매수 → 하향교차 매도",
    "mom12_1":   "12-1 모멘텀 상위 20종목 월간 교체",
}


# ---------------- 데이터 ----------------
def universe():
    import FinanceDataReader as fdr
    df = fdr.StockListing("KRX")
    col = "Code" if "Code" in df.columns else "Symbol"
    df = df[df["Market"].astype(str).str.startswith(("KOSPI", "KOSDAQ"))]
    # 스팩·우선주 제외
    df = df[~df["Name"].astype(str).str.contains("스팩|제\\d+호")]
    df = df[df[col].astype(str).str.endswith("0")]
    return list(zip(df[col].astype(str).str.zfill(6), df["Name"]))


def download(item):
    import FinanceDataReader as fdr
    code, name = item
    for k in range(3):
        try:
            d = fdr.DataReader(code, START_DATA)
            d = d[["Open", "High", "Low", "Close", "Volume"]].dropna()
            d = d[(d["Close"] > 0) & (d["Open"] > 0)]
            return code, name, d
        except Exception:
            time.sleep(1 + k * 2)
    return code, name, None


def demo_data(n=40):
    rng = np.random.default_rng(1)
    idx = pd.bdate_range(START_DATA, "2026-12-15")
    out = []
    for i in range(n):
        r = rng.normal(0.0003, 0.022, len(idx)) + 0.002 * np.sin(np.arange(len(idx)) / (30 + i))
        c = 10000 * np.exp(np.cumsum(r))
        o = c * (1 + rng.normal(0, 0.006, len(idx)))
        d = pd.DataFrame({"Open": o, "High": np.maximum(o, c) * 1.012, "Low": np.minimum(o, c) * 0.988,
                          "Close": c, "Volume": rng.integers(50_000, 400_000, len(idx))}, index=idx)
        out.append((f"{i:06d}", f"DEMO{i}", d))
    return out


# ---------------- 지표 ----------------
def sma(x, n):
    s = pd.Series(x).rolling(n).mean().to_numpy()
    return s


def ema(x, n):
    return pd.Series(x).ewm(span=n, adjust=False).mean().to_numpy()


def rsi(c, n):
    d = np.diff(c, prepend=c[0])
    up = pd.Series(np.clip(d, 0, None)).ewm(alpha=1 / n, adjust=False).mean().to_numpy()
    dn = pd.Series(np.clip(-d, 0, None)).ewm(alpha=1 / n, adjust=False).mean().to_numpy()
    with np.errstate(divide="ignore", invalid="ignore"):
        rs = up / dn
    return 100 - 100 / (1 + rs)


def cross_up(a, b):
    out = np.zeros(len(a), bool)
    out[1:] = (a[1:] > b[1:]) & (a[:-1] <= b[:-1])
    return out


def simulate(o, c, entry, exit_sig, ok, dates_year, start, max_hold=None, atr=None, atr_mult=None, stop_pct=None):
    """신호(종가) → 다음 날 시가 체결. 반환: (진입연도, 수익률, 보유일) 목록"""
    n = len(c)
    trades = []
    i = start
    while i < n - 2:
        if not (entry[i] and ok[i]):
            i += 1
            continue
        e = i + 1
        px = o[e]
        peak = c[e]
        j = e
        while j < n - 1:
            peak = max(peak, c[j])
            stop = (atr is not None and c[j] < peak - atr_mult * atr[j]) or (stop_pct is not None and c[j] <= px * (1 - stop_pct))
            held = j - e + 1
            if exit_sig[j] or stop or (max_hold and held >= max_hold):
                break
            j += 1
        xpx = o[j + 1] if j < n - 1 else c[j]
        r = xpx / px - 1 - COST
        if abs(r) < 5:  # 데이터 오류 방지
            trades.append((dates_year[e], r, j + 1 - e))
        i = j + 1
    return trades


def analyze(args):
    code, name, d = args
    if d is None or len(d) < 400:
        return code, {}, [], []
    o, h, l, c, v = (d[k].to_numpy(float) for k in ("Open", "High", "Low", "Close", "Volume"))
    years = d.index.year.to_numpy()
    start = int(np.searchsorted(d.index.values, np.datetime64(START_TRADE)))
    if start >= len(c) - 30:
        return code, {}, [], []

    val20 = sma(c * v, 20)
    ok = (val20 >= MIN_VALUE) & (c >= MIN_PRICE)

    ma5, ma20, ma50, ma60 = sma(c, 5), sma(c, 20), sma(c, 50), sma(c, 60)
    ma150, ma200 = sma(c, 150), sma(c, 200)
    hi252 = pd.Series(c).rolling(252).max().to_numpy()
    lo252 = pd.Series(c).rolling(252).min().to_numpy()
    prev = np.roll(c, 1); prev[0] = c[0]
    tr = np.maximum.reduce([h - l, abs(h - prev), abs(l - prev)])
    atr14 = sma(tr, 14)
    nan = lambda x: np.nan_to_num(x, nan=-1e18)

    res = {}
    # Envelope 13, 8%
    m13 = sma(c, 13)
    env_lo, env_up = m13 * 0.92, m13 * 1.08
    env_entry = nan(c) <= np.nan_to_num(env_lo, nan=-1)
    res["env_upper"] = simulate(o, c, env_entry, c >= np.nan_to_num(env_up, nan=1e18), ok, years, start, max_hold=120)
    res["env_mid"] = simulate(o, c, env_entry, c >= np.nan_to_num(m13, nan=1e18), ok, years, start, max_hold=60)
    # RSI(2)
    r2 = rsi(c, 2)
    res["rsi2"] = simulate(o, c, (r2 < 10) & (c > np.nan_to_num(ma200, nan=1e18)),
                           c > np.nan_to_num(ma5, nan=1e18), ok, years, start, max_hold=15)
    # 볼린저
    sd20 = pd.Series(c).rolling(20).std().to_numpy()
    res["bb"] = simulate(o, c, c <= np.nan_to_num(ma20 - 2 * sd20, nan=-1),
                         c >= np.nan_to_num(ma20, nan=1e18), ok, years, start, max_hold=40)
    # 트렌드 템플릿
    with np.errstate(invalid="ignore"):
        tt = ((c > ma50) & (ma50 > ma150) & (ma150 > ma200) & (ma200 > np.roll(ma200, 20))
              & (c >= hi252 * 0.75) & (c >= lo252 * 1.3))
        tt_new = tt & ~np.roll(tt, 1)
        below50 = c < ma50
    res["trend"] = simulate(o, c, tt_new, below50, ok, years, start, atr=atr14, atr_mult=2.0)
    # 52주 신고가 돌파
    prev_hi = np.roll(hi252, 1)
    with np.errstate(invalid="ignore"):
        res["high52"] = simulate(o, c, c > prev_hi, below50, ok, years, start)
    # 골든크로스
    res["gcross"] = simulate(o, c, cross_up(ma20, ma60), cross_up(ma60, ma20), ok, years, start)
    # MACD
    macd = ema(c, 12) - ema(c, 26); sig = ema(macd, 9)
    res["macd"] = simulate(o, c, cross_up(macd, sig), cross_up(sig, macd), ok, years, start)

    # 12-1 모멘텀용: 월말 점수와 다음 달(21거래일) 수익
    mom_rows = []
    month = d.index.month.to_numpy()
    ends = np.where(month[:-1] != month[1:])[0]
    for t in ends:
        if t < start or t < 252 or t + 22 >= len(c) or not ok[t]:
            continue
        score = c[t - 21] / c[t - 252] - 1
        fwd = o[t + 22] / o[t + 1] - 1 - COST
        if abs(fwd) < 5:
            mom_rows.append((str(d.index[t].date()), code, score, fwd))

    # 기준선: 아무 날이나 사서 N일 보유 (5일 간격 표본)
    base = []
    for t in range(start, len(c) - 61, 5):
        if not ok[t]:
            continue
        e = o[t + 1]
        base.append((o[t + 6] / e - 1 - COST, o[t + 21] / e - 1 - COST, o[t + 61] / e - 1 - COST))

    return code, res, mom_rows, base


# ---------------- 집계 ----------------
def stats(trades):
    if not len(trades):
        return None
    r = np.array([t[1] for t in trades]); hold = np.array([t[2] for t in trades])
    w, ls = r[r > 0], r[r <= 0]
    pf = w.sum() / -ls.sum() if ls.sum() < 0 else float("inf")
    yrs = np.array([t[0] for t in trades])
    by_year = {int(y): round(float((r[yrs == y] > 0).mean() * 100), 1) for y in np.unique(yrs)}
    early, late = r[yrs <= 2020], r[yrs >= 2021]
    return {
        "trades": int(len(r)),
        "win_rate": round(float((r > 0).mean() * 100), 1),
        "avg_ret": round(float(r.mean() * 100), 2),
        "median_ret": round(float(np.median(r) * 100), 2),
        "avg_win": round(float(w.mean() * 100), 2) if len(w) else 0,
        "avg_loss": round(float(ls.mean() * 100), 2) if len(ls) else 0,
        "payoff": round(float(w.mean() / -ls.mean()), 2) if len(w) and len(ls) and ls.mean() < 0 else None,
        "profit_factor": round(float(pf), 2),
        "p5": round(float(np.percentile(r, 5) * 100), 1),
        "worst": round(float(r.min() * 100), 1),
        "avg_hold": round(float(hold.mean()), 1),
        "win_2016_2020": round(float((early > 0).mean() * 100), 1) if len(early) else None,
        "win_2021_now": round(float((late > 0).mean() * 100), 1) if len(late) else None,
        "avg_2016_2020": round(float(early.mean() * 100), 2) if len(early) else None,
        "avg_2021_now": round(float(late.mean() * 100), 2) if len(late) else None,
        "by_year": by_year,
    }


def main():
    demo = "--demo" in sys.argv
    limit = int(sys.argv[sys.argv.index("--limit") + 1]) if "--limit" in sys.argv else None
    t0 = time.time()
    if demo:
        data = demo_data()
    else:
        uni = universe()
        if limit:
            uni = uni[:limit]
        print(f"종목 {len(uni)}개 다운로드 시작", flush=True)
        data = []
        with ThreadPoolExecutor(8) as ex:
            for k, item in enumerate(ex.map(download, uni), 1):
                data.append(item)
                if k % 250 == 0:
                    print(f"  {k}/{len(uni)} ({time.time() - t0:.0f}s)", flush=True)
    got = sum(1 for _, _, d in data if d is not None)
    print(f"데이터 확보 {got}/{len(data)} ({time.time() - t0:.0f}s)", flush=True)

    all_tr = {k: [] for k in STRATS if k != "mom12_1"}
    mom, base = [], []
    with ProcessPoolExecutor() as ex:
        for code, res, mrows, b in ex.map(analyze, data, chunksize=20):
            for k, v in res.items():
                all_tr[k].extend(v)
            mom.extend(mrows); base.extend(b)
    print(f"분석 완료 ({time.time() - t0:.0f}s)", flush=True)

    # 12-1 모멘텀: 월별 상위 20종목
    mdf = pd.DataFrame(mom, columns=["date", "code", "score", "fwd"])
    mom_tr = []
    for dt, g in mdf.groupby("date"):
        top = g.nlargest(20, "score")
        y = int(dt[:4])
        mom_tr += [(y, f, 21) for f in top["fwd"]]
    summary = {k: stats(v) for k, v in all_tr.items()}
    summary["mom12_1"] = stats(mom_tr)

    b = np.array(base) if base else np.zeros((0, 3))
    baseline = {f"hold_{n}d": {"win_rate": round(float((b[:, i] > 0).mean() * 100), 1),
                               "avg_ret": round(float(b[:, i].mean() * 100), 2)}
                for i, n in enumerate((5, 20, 60))} if len(b) else {}

    out = {
        "generated": datetime.now().strftime("%Y-%m-%d %H:%M"),
        "demo": demo,
        "stocks": got,
        "period": f"{START_TRADE} ~ 최근",
        "rules": {"cost_round_trip_pct": COST * 100, "min_value_krw": MIN_VALUE, "min_price": MIN_PRICE},
        "names": STRATS,
        "baseline": baseline,
        "results": summary,
    }
    OUT.mkdir(exist_ok=True)
    (OUT / ("backtest_demo.json" if demo else "backtest_summary.json")).write_text(
        json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")

    rows = sorted([(k, s) for k, s in summary.items() if s], key=lambda x: -x[1]["win_rate"])
    lines = [f"# 전략별 백테스트 결과 ({out['generated']})", "",
             f"- 종목 {got}개, 기간 {out['period']}, 왕복비용 {COST*100:.2f}%", "",
             "| 전략 | 거래수 | 승률 | 평균수익 | 평균이익 | 평균손실 | 손익비 | PF | 보유일 | 승률 16-20 | 승률 21- |",
             "|---|---|---|---|---|---|---|---|---|---|---|"]
    for k, s in rows:
        lines.append(f"| {STRATS[k]} | {s['trades']:,} | {s['win_rate']}% | {s['avg_ret']}% | {s['avg_win']}% | {s['avg_loss']}% | "
                     f"{s['payoff']} | {s['profit_factor']} | {s['avg_hold']} | {s['win_2016_2020']}% | {s['win_2021_now']}% |")
    lines += ["", "기준선(아무 날이나 매수):"] + [f"- {k}: 승률 {v['win_rate']}%, 평균 {v['avg_ret']}%" for k, v in baseline.items()]
    (OUT / ("backtest_demo.md" if demo else "backtest_report.md")).write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
