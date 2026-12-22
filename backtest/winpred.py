"""종목별 승률 배지가 다음 거래 결과를 얼마나 맞히는지 (전 종목 10년)
각 거래 시점에 '그 종목의 과거 신호 성적'만 보고 예상 → 실제 승률과 비교
A) 그대로 승률 (지금 앱)  B) 전체 평균으로 보정한 승률 (거래 수가 적으면 전체 평균 쪽으로 당김)"""
import json, sys
from concurrent.futures import ThreadPoolExecutor, ProcessPoolExecutor
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent))
import backtest as bt

MODES = {"s": (10, 0.10, False), "o13": (13, 0.08, True)}

def analyze(args):
    code, name, d = args
    if d is None or len(d) < 400: return {}
    o, c, v = d["Open"].to_numpy(float), d["Close"].to_numpy(float), d["Volume"].to_numpy(float)
    n = len(c); ok = (bt.sma(c * v, 20) >= bt.MIN_VALUE) & (c >= bt.MIN_PRICE)
    ma = bt.sma(c, 20); sd = pd.Series(c).rolling(20).std().to_numpy(); prev = np.concatenate([[np.nan], c[:-1]])
    out = {}
    with np.errstate(invalid="ignore"):
        for k, (nn, dn, sec) in MODES.items():
            m = bt.sma(c, nn); eb = (c <= m * (1 - dn)) & (c <= ma - 2 * sd)
            ent = np.concatenate([[False], eb[:-1]]) & (c > prev) & (c > o)
            if sec: ent &= (pd.Series(eb.astype(float)).shift(3).rolling(28).sum() >= 1).to_numpy()
            rs = []; last = -1
            for i in np.flatnonzero(ent):          # 과거 이력은 유동성 조건 없이 전부 (앱 차트와 같음)
                if i <= last or i + 2 >= n or i < 300: continue
                e = i + 1; px = o[e]; j = e
                while j < n - 1 and not (c[j] >= m[j] or c[j] <= px * 0.9 or j - e + 1 >= 60): j += 1
                r = (o[j + 1] if j + 1 < n else c[j]) / px - 1 - bt.COST
                hist = [x[1] for x in rs]
                rs.append((bool(ok[i]) and d.index[e].year >= 2016, r, len(hist), sum(1 for x in hist if x > 0), float(np.mean(hist)) if hist else 0.0))
                last = j
            out[k] = [x[1:] for x in rs if x[0]]
    return out

def main():
    with ThreadPoolExecutor(8) as ex: data = list(ex.map(bt.download, bt.universe()))
    allr = {}
    with ProcessPoolExecutor() as ex:
        for res in ex.map(analyze, data, chunksize=20):
            for k, v in res.items(): allr.setdefault(k, []).extend(v)
    L = []
    for k, rows in allr.items():
        a = np.array(rows, float); r, nh, wh, avg_h = a[:, 0], a[:, 1], a[:, 2], a[:, 3]
        base = (r > 0).mean()
        L += [f"## {k}  (거래 {len(r):,} · 전체 승률 {base*100:.1f}%)", "| 예측 방식 | 예상 구간 | 거래 | 실제 승률 | 실제 평균 |", "|---|---|---|---|---|"]
        raw = np.where(nh > 0, wh / np.maximum(nh, 1), np.nan)
        for K in (0, 5, 10, 20):
            pred = (wh + K * base) / (nh + K) if K else raw
            for lo_, hi_ in ((0, .4), (.4, .55), (.55, .65), (.65, .75), (.75, 1.01)):
                msk = (pred >= lo_) & (pred < hi_) & (nh > 0)
                if msk.sum() < 50: continue
                L.append(f"| {'그대로' if not K else f'보정 K={K}'} | {lo_*100:.0f}~{min(hi_,1)*100:.0f}% | {msk.sum():,} | {(r[msk]>0).mean()*100:.1f}% | {r[msk].mean()*100:.2f}% |")
            msk = nh > 0
            if K: L.append(f"| 보정 K={K} 오차 | (예상−실제)² 평균 | {msk.sum():,} | {np.mean((pred[msk] - (r[msk] > 0)) ** 2):.4f} | |")
            else: L.append(f"| 그대로 오차 | (예상−실제)² 평균 | {msk.sum():,} | {np.mean((raw[msk] - (r[msk] > 0)) ** 2):.4f} | |")
        L.append(f"| 기록 없음 | 첫 신호 | {(nh==0).sum():,} | {(r[nh==0]>0).mean()*100:.1f}% | {r[nh==0].mean()*100:.2f}% |")
        L.append("")
    bt.OUT.mkdir(exist_ok=True); (bt.OUT / "winpred_report.md").write_text("\n".join(L), encoding="utf-8"); print("\n".join(L))

if __name__ == "__main__": main()
