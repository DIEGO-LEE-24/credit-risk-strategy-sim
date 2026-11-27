"""UCI id 350 데이터 내려받기 + sha256 확인.

사용: .venv\\Scripts\\python.exe -I src\\download_data.py
원본 xls는 git에 넣지 않는다(data/raw/ 는 .gitignore). 대신 data/SHA256SUMS.txt 로 같은 파일인지 확인한다.
"""
import hashlib
import sys
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw"
URL = "https://archive.ics.uci.edu/static/public/350/default+of+credit+card+clients.zip"
ZIP_PATH = RAW / "uci350.zip"
XLS_NAME = "default of credit card clients.xls"
SUMS = ROOT / "data" / "SHA256SUMS.txt"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    RAW.mkdir(parents=True, exist_ok=True)
    if not ZIP_PATH.exists():
        urllib.request.urlretrieve(URL, ZIP_PATH)
    with zipfile.ZipFile(ZIP_PATH) as z:
        names = z.namelist()
        if XLS_NAME not in names:
            print(f"zip 안에 {XLS_NAME} 없음: {names}")
            return 1
        # 경로 조작 방지: 정해진 파일 하나만 꺼낸다
        (RAW / XLS_NAME).write_bytes(z.read(XLS_NAME))
    got = {ZIP_PATH.name: sha256(ZIP_PATH), XLS_NAME: sha256(RAW / XLS_NAME)}
    if SUMS.exists():
        expected = {}
        for line in SUMS.read_text(encoding="utf-8").splitlines():
            if line.strip():
                h, name = line.split("  ", 1)
                expected[name] = h
        bad = [n for n in expected if expected[n] != got.get(n)]
        if bad:
            print("sha256 불일치:", bad)
            return 1
        print("sha256 일치")
    else:
        SUMS.write_text("".join(f"{h}  {n}\n" for n, h in got.items()), encoding="utf-8")
        print("SHA256SUMS.txt 작성")
    for n, h in got.items():
        print(h, n)
    return 0


if __name__ == "__main__":
    sys.exit(main())
