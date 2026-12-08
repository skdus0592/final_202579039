"""clean.py — 원본(raw/따릉이_A.csv)을 읽어 고친 데이터를 data/clean.csv로 저장한다.

명세
- 입력: raw/따릉이_A.csv (A 그룹 원본, UTF-8 BOM)
- 출력: data/clean.csv, 화면에 결함별 처리 줄 수
- 하면 안 되는 일: 원본 파일을 고치거나 지우지 않는다. 다른 그룹 파일을 읽지 않는다
- 실패 시 동작: 원본이 없거나 열이 모자라면 이유를 출력하고 종료 코드 1로 끝낸다
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

BASE = Path(__file__).resolve().parent
RAW = BASE / "raw" / "따릉이_A.csv"
OUT = BASE / "data" / "clean.csv"

NEEDED = ["날짜", "요일", "대여소번호", "대여소유형", "거치대수", "기온",
          "강수량", "풍속", "담당자연락처", "대여건수", "대여수준"]
DAY_MAP = {
    "월": "월", "월요일": "월", "Mon": "월",
    "화": "화", "화요일": "화", "Tue": "화",
    "수": "수", "수요일": "수", "Wed": "수",
    "목": "목", "목요일": "목", "Thu": "목",
    "금": "금", "금요일": "금", "Fri": "금",
    "토": "토", "토요일": "토", "Sat": "토",
    "일": "일", "일요일": "일", "Sun": "일",
}
MISSING_CODE = -99.0      # 기온 열에 결측 대신 들어간 값
LOW_COUNT = 17            # '많음'인데 대여건수가 이보다 적으면 정답 오류로 본다
HIGH_COUNT = 50           # '적음'인데 대여건수가 이 이상이면 정답 오류로 본다


def main():
    if not RAW.exists():
        print(f"[오류] 원본이 없습니다: {RAW}")
        print("강의 저장소에서 따릉이_A.csv를 받아 raw/ 폴더에 넣으세요.")
        sys.exit(1)

    df = pd.read_csv(RAW, encoding="utf-8-sig", dtype=str)
    missing_cols = [c for c in NEEDED if c not in df.columns]
    if missing_cols:
        print(f"[오류] 원본에 없는 열: {missing_cols}")
        sys.exit(1)

    print(f"원본: {len(df)}줄, {df.shape[1]}열")
    log = []

    # 1. 완전히 같은 줄(중복)
    n = df.duplicated().sum()
    df = df.drop_duplicates().reset_index(drop=True)
    log.append(("1", "전체 열", n, "완전 중복 줄 삭제"))

    # 2. 요일 표기 통일 (토요일, Sat → 토)
    n = (~df["요일"].isin(list("월화수목금토일"))).sum()
    df["요일"] = df["요일"].str.strip().map(DAY_MAP)
    if df["요일"].isna().any():
        print("[오류] 알 수 없는 요일 표기가 있습니다.")
        sys.exit(1)
    log.append(("2", "요일", n, "토요일·Sat 등을 한 글자(월~일)로 통일"))

    # 3. 기온에 붙은 '도' 제거 후 숫자로
    n = df["기온"].str.contains("도", na=False).sum()
    df["기온"] = pd.to_numeric(df["기온"].str.replace("도", "", regex=False).str.strip(),
                             errors="raise")
    log.append(("3", "기온", n, "'도' 글자 제거 후 숫자로 변환"))

    # 4. 기온 -99 → 결측
    n = (df["기온"] == MISSING_CODE).sum()
    df.loc[df["기온"] == MISSING_CODE, "기온"] = np.nan
    log.append(("4", "기온", n, "-99(결측 코드)를 빈칸으로 바꿈 → train.py에서 훈련 중앙값으로 채움"))

    # 5. 강수량 빈칸 (값은 train.py 파이프라인에서 채움)
    df["강수량"] = pd.to_numeric(df["강수량"], errors="raise")
    n = df["강수량"].isna().sum()
    log.append(("5", "강수량", n, "빈칸 확인 → train.py에서 훈련 중앙값으로 채움"))

    # 6. 거치대수 음수 → 부호 제거
    df["거치대수"] = pd.to_numeric(df["거치대수"], errors="raise").astype(int)
    n = (df["거치대수"] < 0).sum()
    df["거치대수"] = df["거치대수"].abs()
    log.append(("6", "거치대수", n, "음수를 절댓값(양수)으로 바꿈"))

    # 7. 개인정보 열 삭제
    n = df["담당자연락처"].notna().sum()
    df = df.drop(columns=["담당자연락처"])
    log.append(("7", "담당자연락처", n, "전화번호 형태의 개인정보 열 삭제"))

    # 8. 대여건수: 정답을 알려 주는 열 → 입력에서 제외 (해석용으로만 남김)
    df["대여건수"] = pd.to_numeric(df["대여건수"], errors="raise").astype(int)
    log.append(("8", "대여건수", len(df), "정답 누수 열. train.py 입력에서 제외(틀린 사례 해석용으로만 보관)"))

    # 9. 정답이 대여건수와 크게 어긋나는 줄 삭제
    bad = ((df["대여수준"] == "많음") & (df["대여건수"] < LOW_COUNT)) | \
          ((df["대여수준"] == "적음") & (df["대여건수"] >= HIGH_COUNT))
    n = bad.sum()
    df = df[~bad].reset_index(drop=True)
    log.append(("9", "대여수준", n,
                f"'많음'인데 대여건수<{LOW_COUNT}, '적음'인데 대여건수≥{HIGH_COUNT}인 줄 삭제"))

    # 마지막 점검: 남은 값이 있을 수 있는 범위인지
    assert (df["거치대수"] > 0).all()
    assert (df["강수량"].dropna() >= 0).all()
    assert (df["풍속"].astype(float) >= 0).all()
    assert df["대여수준"].isin(["많음", "적음"]).all()

    print("\n번호 | 열 | 줄 수 | 처리")
    for num, col, cnt, how in log:
        print(f"{num} | {col} | {cnt} | {how}")

    OUT.parent.mkdir(exist_ok=True)
    df.to_csv(OUT, index=False, encoding="utf-8-sig")
    print(f"\n저장: {OUT.relative_to(BASE)} ({len(df)}줄, {df.shape[1]}열)")
    print("남은 빈칸:", df.isna().sum()[df.isna().sum() > 0].to_dict())
    print("대여수준:", df["대여수준"].value_counts().to_dict())


if __name__ == "__main__":
    main()
