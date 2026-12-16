"""
트렌드 템플릿 스크리너 → docs/signals.json 생성 (휴대폰 앱이 이 파일을 읽음)

  python screener.py          # 실제 데이터 (GitHub Actions에서 매일 자동 실행)
  python screener.py --demo   # 가상 데이터로 화면 테스트

종목 범위
  watchlist.txt 에 종목코드가 있으면 그 종목만,
  비어 있으면 코스피+코스닥 시가총액 상위 TOP_N 종목을 스캔합니다.
"""

import json
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd

TOP_N = 200
ATR_PERIOD = 14
ATR_MULT = 2.0
SPARK_DAYS = 120
ROOT = Path(__file__).parent
OUT = ROOT / "docs" / "signals.json"
KST = timezone(timedelta(hours=9))


# ---------- 데이터 ----------
def load_universe():
    wl = ROOT / "watchlist.txt"
    codes = []
    if wl.exists():
        for line in wl.read_text(encoding="utf-8").splitlines():
            line = line.split("#")[0].strip()
            if line:
                codes.append(line[:6])
    import FinanceDataReader as fdr
    listing = pd.concat([fdr.StockListing("KOSPI").assign(Market="KOSPI"),
                         fdr.StockListing("KOSDAQ").assign(Market="KOSDAQ")])
    code_col = "Code" if "Code" in listing.columns else "Symbol"
    listing = listing.rename(columns={code_col: "Code"})
    names = dict(zip(listing["Code"], listing["Name"]))
    markets = dict(zip(listing["Code"], listing["Market"]))
    if not codes:
        cap_col = "Marcap" if "Marcap" in listing.columns else listing.columns[-1]
        codes = (listing.sort_values(cap_col, ascending=False)["Code"]
                 .head(TOP_N).tolist())
    return [(c, names.get(c, c), markets.get(c, "")) for c in codes]


def load_prices(code):
    import FinanceDataReader as fdr
    start = (datetime.now(KST) - timedelta(days=550)).strftime("%Y-%m-%d")
    df = fdr.DataReader(code, start)
    return df[["Open", "High", "Low", "Close"]].dropna()


def demo_universe():
    rng = np.random.default_rng(5)
    names = ["가나전자", "다라바이오", "마바화학", "사아반도체", "자차금융", "카타건설",
             "파하게임", "한빛에너지", "누리통신", "미래로봇", "동해조선", "서울식품"]
    out = []
    for i, n in enumerate(names):
        drift = rng.normal(0.0008, 0.0012)
        r = rng.normal(drift, 0.02, 400)
        if i % 4 == 0:
            r[-60:] += 0.004          # 최근 강한 상승 → 매수 신호 후보
        if i % 5 == 1:
            r[-8:] -= 0.02            # 최근 급락 → 50일선 이탈 후보
        c = 20000 * np.exp(np.cumsum(r))
        d = pd.bdate_range(end=datetime.now(KST).date(), periods=400)
        df = pd.DataFrame({"Close": c}, index=d)
        df["Open"] = c * (1 + rng.normal(0, 0.004, 400))
        df["High"] = df[["Open", "Close"]].max(axis=1) * 1.01
        df["Low"] = df[["Open", "Close"]].min(axis=1) * 0.99
        out.append((f"{100000 + i * 1111:06d}", n, "KOSPI" if i % 2 else "KOSDAQ", df))
    return out


# ---------- 지표 ----------
def analyze(df):
    if len(df) < 260:
        return None
    c = df["Close"]
    ma50, ma150, ma200 = (c.rolling(n).mean() for n in (50, 150, 200))
    hi52, lo52 = c.rolling(252).max(), c.rolling(252).min()
    prev = c.shift(1)
    tr = pd.concat([df["High"] - df["Low"], (df["High"] - prev).abs(),
                    (df["Low"] - prev).abs()], axis=1).max(axis=1)
    atr = tr.rolling(ATR_PERIOD).mean()
    delta = c.diff()
    gain = delta.clip(lower=0).rolling(14).mean()
    loss = (-delta.clip(upper=0)).rolling(14).mean()
    rsi = 100 - 100 / (1 + gain / loss.replace(0, np.nan))

    ok = ((c > ma50) & (ma50 > ma150) & (ma150 > ma200)
          & (ma200 > ma200.shift(20)) & (c >= hi52 * 0.75) & (c >= lo52 * 1.30))

    now, before = bool(ok.iloc[-1]), bool(ok.iloc[-2])
    broke50 = c.iloc[-1] < ma50.iloc[-1] and c.iloc[-2] >= ma50.iloc[-2]
    was_trend = bool(ok.iloc[-10:-1].any())

    if now and not before:
        signal = "buy"            # 오늘 처음 조건 충족
    elif now:
        signal = "trend"          # 조건 유지 중
    elif was_trend and (broke50 or c.iloc[-1] < ma50.iloc[-1]):
        signal = "sell"           # 최근 추세였는데 50일선 이탈
    else:
        return None

    last = float(c.iloc[-1])
    return {
        "signal": signal,
        "price": round(last),
        "change": round((last / float(c.iloc[-2]) - 1) * 100, 2),
        "ma50": round(float(ma50.iloc[-1])),
        "stop": round(last - ATR_MULT * float(atr.iloc[-1])),
        "fromHigh": round((last / float(hi52.iloc[-1]) - 1) * 100, 1),
        "rsi": round(float(rsi.iloc[-1]), 1),
        "spark": [round(float(x)) for x in c.iloc[-SPARK_DAYS:]],
        "ma50Spark": [round(float(x)) for x in ma50.iloc[-SPARK_DAYS:]],
    }


def main():
    demo = "--demo" in sys.argv
    results, scanned, errors = [], 0, 0
    if demo:
        items = [(code, name, mk, df) for code, name, mk, df in demo_universe()]
    else:
        items = [(code, name, mk, None) for code, name, mk in load_universe()]

    for code, name, market, df in items:
        try:
            if df is None:
                df = load_prices(code)
                time.sleep(0.15)
            r = analyze(df)
            scanned += 1
            if r:
                results.append({"code": code, "name": name, "market": market, **r})
        except Exception as e:
            errors += 1
            print(f"[skip] {code} {name}: {e}")

    order = {"buy": 0, "sell": 1, "trend": 2}
    results.sort(key=lambda x: (order[x["signal"]], x["fromHigh"] * -1))
    data = {
        "updated": datetime.now(KST).strftime("%Y-%m-%d %H:%M"),
        "scanned": scanned,
        "errors": errors,
        "demo": demo,
        "stocks": results,
    }
    OUT.parent.mkdir(exist_ok=True)
    OUT.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    counts = {k: sum(1 for x in results if x["signal"] == k) for k in order}
    print(f"스캔 {scanned}종목 | 매수 {counts['buy']} · 매도 {counts['sell']} · 추세유지 {counts['trend']} → {OUT}")


if __name__ == "__main__":
    main()
