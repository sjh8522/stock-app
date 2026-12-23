"""릴리스: 버전 올리기 + 앱 안 업데이트 파일(docs/app) 만들기
사용: python tools/release.py "3.19" "바뀐 내용 한 줄" [--apk]
  --apk : 네이티브(자바) 코드가 바뀌어 새 APK 설치가 꼭 필요한 업데이트 (minApp 을 이번 버전으로)"""
import json, re, sys
from pathlib import Path
R = Path(__file__).resolve().parent.parent
G = R / "android/app/build.gradle"; H = R / "android/app/src/main/assets/www/index.html"; D = R / "docs/app"
name, notes = sys.argv[1], (sys.argv[2] if len(sys.argv) > 2 else "")
g = G.read_text(encoding="utf-8")
code = int(re.search(r"versionCode (\d+)", g).group(1)) + 1
g = re.sub(r"versionCode \d+", f"versionCode {code}", g); g = re.sub(r"versionName '[^']*'", f"versionName '{name}'", g)
G.write_text(g, encoding="utf-8")
h = re.sub(r"const APP_V = \d+;", f"const APP_V = {code};", H.read_text(encoding="utf-8"))
h = re.sub(r'const APP_NAME = "[^"]*";', f'const APP_NAME = "{name}";', h)
H.write_text(h, encoding="utf-8")
D.mkdir(parents=True, exist_ok=True); (D / "index.html").write_text(h, encoding="utf-8")
vf = D / "version.json"; old = json.loads(vf.read_text()) if vf.exists() else {}
min_app = code if "--apk" in sys.argv else old.get("minApp", code)
vf.write_text(json.dumps({"v": code, "name": name, "notes": notes, "minApp": min_app}, ensure_ascii=False), encoding="utf-8")
print(f"versionCode {code} · {name} · minApp {min_app}")
