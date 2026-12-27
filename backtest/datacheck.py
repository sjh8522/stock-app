import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np, pandas as pd
import backtest as bt
from portfolio2 import analyze
L = []
for code, name in (("005930", "삼성전자"), ("011790", "SKC"), ("454910", "두산로보틱스"), ("000660", "SK하이닉스")):
    r = bt.download((code, name)); d = r[2]
    if d is None: L.append(f"{name}: 없음"); continue
    c = d["Close"]; ch = c.pct_change()
    L.append(f"{name}: {d.index[0].date()}~{d.index[-1].date()} 봉 {len(d)} · 첫 종가 {c.iloc[0]:.0f} · 끝 {c.iloc[-1]:.0f} · 하루 −30% 넘는 날 {int((ch < -0.3).sum())}개 {list(c.index[ch < -0.3].date)[:3]}")
    if code == "005930": L.append("  2018-04~05 종가: " + ", ".join(f"{i.date()} {v:.0f}" for i, v in c['2018-04-25':'2018-05-08'].items()))
    res = analyze(r)
    for k, tr in res.items():
        if tr:
            rr = np.array([t[2] for t in tr]); L.append(f"  {k}: {len(tr)}회 승률 {(rr > 0).mean()*100:.0f}% 평균 {rr.mean()*100:.1f}% 중간 {np.median(rr)*100:.1f}% · 예: " + "; ".join(f"{t[0]}→{t[1]} {t[2]*100:+.1f}%" for t in tr[-3:]))
print("\n".join(L)); bt.OUT.mkdir(exist_ok=True); (bt.OUT / "datacheck.txt").write_text("\n".join(L), encoding="utf-8")
