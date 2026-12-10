"""app.py — 대여소의 하루 조건을 넣으면 대여 '많음/적음'을 예측하는 Streamlit 앱.

명세
- 입력: 화면에서 받은 요일, 대여소 유형, 거치대 수, 기온, 강수량, 풍속 / results/model.joblib
- 출력: 예측 결과와 '많음' 확률, 범위 밖 경고, 한계 안내문, 사이드바의 앱·모델 설명
- 하면 안 되는 일: raw/ 원본이나 data/를 읽지 않는다(배포 저장소에 raw/가 없다)
- 실패 시 동작: 모델 파일이 없으면 안내를 띄우고 멈춘다. 있을 수 없는 값은 예측하지 않고 거절한다
"""
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

MODEL_PATH = Path(__file__).resolve().parent / "results" / "model.joblib"

LIMITS = [
    "가상 데이터(서울시 실제 기록 아님)로 학습했으므로 실제 따릉이 대여소 운영 판단에 쓰면 안 됩니다.",
    "학습한 기간은 2026년 3월부터 11월까지입니다. 12월부터 2월까지의 한겨울과 학습 범위 밖 날씨(예: 폭우, 영하 5도 이하)에서는 예측을 믿기 어렵습니다.",
    "입력은 요일·대여소 유형·거치대 수·날씨뿐입니다. 공휴일, 행사, 대여소 주변 공사처럼 대여에 영향을 주는 다른 사정은 반영하지 못합니다.",
    "테스트 정확도는 약 0.88이며, 실제 '많음'인 날을 '적음'으로 놓치는 경우(재현율 0.77)가 반대 경우보다 많습니다.",
]

st.set_page_config(page_title="따릉이 대여 예측", page_icon="🚲", layout="centered")


@st.cache_resource
def load_bundle():
    return joblib.load(MODEL_PATH)


if not MODEL_PATH.exists():
    st.error("results/model.joblib 이 없습니다. python train.py 를 먼저 실행하세요.")
    st.stop()

bundle = load_bundle()
model, ranges, cats = bundle["model"], bundle["ranges"], bundle["categories"]

# ---------- 사이드바: 앱 설명 ----------
with st.sidebar:
    st.header("🚲 앱 소개")
    st.write("대여소의 하루 조건을 넣으면 그날 대여가 「많음」인지 「적음」인지 알려 주는 앱입니다.")

    st.subheader("사용 방법")
    st.markdown(
        "1. 요일과 대여소 유형을 고릅니다.\n"
        "2. 거치대 수와 그날의 날씨(기온·강수량·풍속)를 넣습니다.\n"
        "3. 아래 **예측 결과**를 확인합니다."
    )

    st.subheader("사용한 모델")
    st.markdown(
        f"- 모델: **{bundle['name']}**\n"
        f"- 테스트 정확도: **{bundle['test_accuracy']:.3f}**\n"
        "- 비교 기준(전부 「적음」으로 찍기): 0.706"
    )

    st.subheader("학습한 값의 범위")
    st.caption("이 범위를 벗어나면 화면에 경고가 뜹니다.")
    units = {"거치대수": "개", "기온": "℃", "강수량": "mm", "풍속": "m/s"}
    st.markdown("\n".join(f"- {c}: {lo:g}{units[c]}부터 {hi:g}{units[c]}까지" for c, (lo, hi) in ranges.items()))

    st.divider()
    st.caption("데이터: 딥러닝기초 기말 프로젝트 A 그룹 가상 데이터")

# ---------- 본문 ----------
st.title("🚲 따릉이 대여 많음/적음 예측")
st.caption("대여소의 하루 조건을 넣으면 그날 대여가 「많음」인지 「적음」인지 분류합니다.")

st.subheader("입력")
c1, c2 = st.columns(2)
with c1:
    day = st.selectbox("요일", ["월", "화", "수", "목", "금", "토", "일"])
    kind = st.selectbox("대여소 유형", cats["대여소유형"])
    docks = st.number_input("거치대 수", value=20, step=1)
with c2:
    temp = st.number_input("기온(℃)", value=20.0, step=0.5, format="%.1f")
    rain = st.number_input("강수량(mm)", value=0.0, step=0.5, format="%.1f")
    wind = st.number_input("풍속(m/s)", value=2.0, step=0.1, format="%.1f")

# 1) 있을 수 없는 값 → 거절
errors = []
if docks <= 0:
    errors.append("거치대 수는 1 이상이어야 합니다.")
if not -40 <= temp <= 50:
    errors.append("기온은 -40℃에서 50℃ 사이여야 합니다. (-99 같은 결측 표시는 넣을 수 없습니다)")
if rain < 0:
    errors.append("강수량은 음수일 수 없습니다.")
if wind < 0:
    errors.append("풍속은 음수일 수 없습니다.")
if errors:
    for e in errors:
        st.error(e)
    st.stop()

# 2) 배운 범위 밖 값 → 경고 후 예측
values = {"거치대수": docks, "기온": temp, "강수량": rain, "풍속": wind}
for col, v in values.items():
    lo, hi = ranges[col]
    if v < lo or v > hi:
        st.warning(f"{col} {v:g}은(는) 학습한 범위({lo:g}부터 {hi:g}까지) 밖이라 예측을 믿기 어렵습니다.")

X = pd.DataFrame([{"요일": day, "대여소유형": kind, **values}])
pred = model.predict(X)[0]
p_many = model.predict_proba(X)[0][list(model.classes_).index("많음")]

st.subheader("예측 결과")
if pred == "많음":
    st.success(f"대여 **많음** (많음일 확률 {p_many:.0%})")
else:
    st.info(f"대여 **적음** (많음일 확률 {p_many:.0%})")
st.caption(f"사용 모델: {bundle['name']} · 테스트 정확도 {bundle['test_accuracy']:.3f}")

st.subheader("이 앱의 한계")
for i, t in enumerate(LIMITS, 1):
    st.markdown(f"{i}. {t}")
