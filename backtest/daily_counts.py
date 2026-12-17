"""최근 1년 동안 날마다 매수 신호가 몇 개씩 나왔는지 (스캐너와 같은 규칙·유동성 조건)"""
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import backtest as bt

bt.START_DATA = "2025-06-01"


def per_stock(args):
    code, name, d = args
    out = {}
    if d is None or len(d) < 120:
        return out
    o, c, v = d["Open"].to_numpy(float), d["Close"].to_numpy(float), d["Volume"].to_numpy(float)
    ok = (bt.sma(c * v, 20) >= bt.MIN_VALUE) & (c >= bt.MIN_PRICE)
    m13, ma20 = bt.sma(c, 13), bt.sma(c, 20)
    sd = pd.Series(c).rolling(20).std().to_numpy()
    with np.errstate(invalid="ignore"):
        eb = (c <= m13 * 0.92) & (c <= ma20 - 2 * sd)
    dates = [str(x.date()) for x in d.index]
    for i in range(31, len(c)):
        if not ok[i]:
            continue
        first = eb[i - 1] and c[i] > c[i - 1] and c[i] > o[i]
        if not (first or eb[i]):
            continue
        r = out.setdefault(dates[i], [0, 0, 0])
        if eb[i]:
            r[2] += 1
        if first:
            r[0] += 1
            if eb[max(0, i - 30):i - 2].any():
                r[1] += 1
    return out


def main():
    with ThreadPoolExecutor(8) as ex:
        data = list(ex.map(bt.download, bt.universe()))
    agg = {}
    for res in map(per_stock, data):
        for k, (a, b, e) in res.items():
            r = agg.setdefault(k, [0, 0, 0]); r[0] += a; r[1] += b; r[2] += e
    all_days = sorted({str(x.date()) for _, _, d in data if d is not None for x in d.index if str(x.date()) >= "2025-12-15"})
    rows = [(dday, *agg.get(dday, [0, 0, 0])) for dday in all_days]
    df = pd.DataFrame(rows, columns=["date", "first_bounce", "second_bottom", "breach"])
    s = df.describe().round(2)
    lines = [f"기간 {df.date.iloc[0]} ~ {df.date.iloc[-1]} ({len(df)}거래일)",
             f"반등(이전 규칙) 하루 평균 {df.first_bounce.mean():.1f}개, 중앙값 {df.first_bounce.median():.0f}, 0개인 날 {(df.first_bounce == 0).mean()*100:.0f}%",
             f"두 번째 바닥(현재 규칙) 하루 평균 {df.second_bottom.mean():.1f}개, 중앙값 {df.second_bottom.median():.0f}, 0개인 날 {(df.second_bottom == 0).mean()*100:.0f}%",
             f"이탈(매수 대기) 하루 평균 {df.breach.mean():.1f}개",
             "", "최근 20거래일:"] + [f"{r.date}  반등 {r.first_bounce:>3}  두번째바닥 {r.second_bottom:>3}  이탈 {r.breach:>3}" for r in df.tail(20).itertuples()]
    bt.OUT.mkdir(exist_ok=True)
    (bt.OUT / "daily_counts.md").write_text("\n".join(lines), encoding="utf-8")
    df.to_csv(bt.OUT / "daily_counts.csv", index=False)
    print("\n".join(lines))


if __name__ == "__main__":
    main()
