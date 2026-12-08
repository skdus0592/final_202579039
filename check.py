"""check.py — 제출 전 점검 여덟 가지 (표 14.2).

명세
- 입력: 이 폴더의 파일들. 선택: 결과를 저장할 파일 경로 하나 (예: python check.py check_final.txt)
- 출력: 검사마다 한 줄에 PASS/FAIL, 마지막 줄에 'FAIL n개'
- 하면 안 되는 일: 파일을 고치거나 지우지 않는다(결과 파일 쓰기만 예외). 파이썬 파일을 실행하지 않는다
- 실패 시 동작: 검사 하나가 오류를 내도 그 검사만 FAIL로 적고 나머지 검사를 계속한다
"""
import ast
import csv
import re
import sys
from pathlib import Path

BASE = Path(__file__).resolve().parent
SKIP_DIRS = {"raw", ".venv", "venv", "__pycache__", ".git"}
# 빈칸 표시: 템플릿 자리표시와 아직 안 쓴 칸
BLANKS = ["TODO", "TBD", "[입력]", "[출력]", "___", "(직접 작성)", "작성 예정"]
SECRET = re.compile(r"""(api[_-]?key|secret[_-]?key|access[_-]?token)\s*[:=]\s*["'][^"']{4,}["']""", re.I)
PHONE = re.compile(r"01[016789][-. ]?\d{3,4}[-. ]?\d{4}")
EMAIL = re.compile(r"[\w.+-]+@[\w-]+\.[\w.]+")
PII_COLS = ["이름", "성명", "학번", "연락처", "전화", "휴대폰", "주소", "이메일"]


def files(pattern):
    return [p for p in BASE.rglob(pattern) if not (set(p.relative_to(BASE).parts) & SKIP_DIRS)]


def read(p):
    return Path(p).read_text(encoding="utf-8-sig")


def blanks_in(text):
    return [b for b in BLANKS if b in text]


def c1_readme():
    p = BASE / "README.md"
    if not p.exists():
        return False, "README.md 없음"
    text = read(p)
    if not any("넣으면" in line and "분류" in line for line in text.splitlines()):
        return False, "「넣으면 … 분류한다」 문장 없음"
    b = blanks_in(text)
    return (not b), ("빈칸 표시 없음" if not b else f"빈칸 표시 남음: {b}")


def c2_data():
    p = BASE / "data" / "clean.csv"
    if not p.exists():
        return False, "data/clean.csv 없음"
    n = len(read(p).splitlines())
    return n >= 100, f"{n}줄"


def c3_syntax():
    bad = []
    pys = files("*.py")
    for p in pys:
        try:
            ast.parse(read(p), filename=str(p))
        except SyntaxError as e:
            bad.append(f"{p.name}:{e.lineno}")
    return (not bad), (f".py {len(pys)}개 문법 정상" if not bad else f"문법 오류: {bad}")


def c4_evidence():
    log = BASE / "results" / "train_log.txt"
    others = [BASE / "train.py", BASE / "clean.py", BASE / "data" / "clean.csv"]
    missing = [str(p.relative_to(BASE)) for p in [log] + others if not p.exists()]
    if missing:
        return False, f"없음: {missing}"
    newer = [p.name for p in others if p.stat().st_mtime > log.stat().st_mtime]
    return (not newer), ("train_log.txt가 가장 최근" if not newer else f"로그보다 나중에 바뀐 파일: {newer}")


def c5_wrong():
    p = BASE / "results" / "wrong_examples.csv"
    return p.exists(), ("있음" if p.exists() else "없음")


def c6_secret():
    hits = []
    for p in files("*.py") + files("*.md") + files("*.txt") + files("*.toml") + files("*.env"):
        for i, line in enumerate(read(p).splitlines(), 1):
            if SECRET.search(line):
                hits.append(f"{p.name}:{i}")
    return (not hits), ("비밀키 형태 없음" if not hits else f"의심 줄: {hits}")


def c7_privacy():
    p = BASE / "data" / "clean.csv"
    if not p.exists():
        return False, "data/clean.csv 없음"
    with open(p, encoding="utf-8-sig", newline="") as f:
        rows = list(csv.reader(f))
    header, body = rows[0], rows[1:]
    bad_cols = [c for c in header if any(k in c for k in PII_COLS)]
    bad_vals = sum(1 for r in body for v in r if PHONE.search(v) or EMAIL.search(v))
    ok = not bad_cols and bad_vals == 0
    return ok, ("개인정보 열·값 없음" if ok else f"열 {bad_cols}, 의심 값 {bad_vals}개")


def c8_ailog():
    p = BASE / "AI_LOG.md"
    if not p.exists():
        return False, "AI_LOG.md 없음"
    b = blanks_in(read(p))
    return (not b), ("빈칸 표시 없음" if not b else f"빈칸 표시 남음: {b}")


CHECKS = [("1 README", c1_readme), ("2 데이터", c2_data), ("3 코드 문법", c3_syntax),
          ("4 실행 증거", c4_evidence), ("5 틀린 사례", c5_wrong), ("6 비밀키", c6_secret),
          ("7 개인정보", c7_privacy), ("8 AI 기록", c8_ailog)]


def main():
    lines, fails = [], 0
    for name, fn in CHECKS:
        try:
            ok, why = fn()
        except Exception as e:  # 검사 하나가 실패해도 나머지는 계속
            ok, why = False, f"검사 오류: {e}"
        fails += not ok
        lines.append(f"{'PASS' if ok else 'FAIL'}  {name} — {why}")
    lines.append(f"FAIL {fails}개")
    print("\n".join(lines))
    if len(sys.argv) > 1:
        Path(sys.argv[1]).write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
