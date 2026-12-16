"""앱에 넣을 종목 목록(코스피·코스닥 전 종목)을 만듭니다. GitHub Actions 빌드 때 자동 실행."""
import json
from pathlib import Path

import FinanceDataReader as fdr

OUT = Path(__file__).parent / "app/src/main/assets/www/stocks.json"

df = fdr.StockListing("KRX")
code_col = "Code" if "Code" in df.columns else "Symbol"
rows = []
for _, r in df.iterrows():
    market = str(r.get("Market", ""))
    if not market.startswith(("KOSPI", "KOSDAQ")):
        continue
    code = str(r[code_col]).zfill(6)
    rows.append([code, str(r["Name"]), "KOSDAQ" if market.startswith("KOSDAQ") else "KOSPI"])

if len(rows) < 1000:
    raise SystemExit(f"종목 수가 너무 적어요({len(rows)}). 기존 목록을 유지합니다.")
OUT.write_text(json.dumps(rows, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
print(f"{len(rows)}종목 저장 → {OUT}")
