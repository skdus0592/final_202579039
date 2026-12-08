"""train.py — data/clean.csv로 기준선과 모델 세 개를 비교하고 결과를 results/에 저장한다.

명세
- 입력: data/clean.csv (clean.py가 만든 파일)
- 출력: results/train_log.txt(화면 출력 전부), results/wrong_examples.csv, results/model.joblib
- 하면 안 되는 일: 테스트 데이터로 전처리를 맞추지 않는다(분할 먼저, make_pipeline).
  대여건수(정답 누수 열)를 입력에 넣지 않는다. raw/ 원본을 읽지 않는다
- 실패 시 동작: clean.csv가 없으면 clean.py를 먼저 실행하라고 출력하고 종료 코드 1로 끝낸다
"""
import sys
import warnings
from pathlib import Path

import joblib
import pandas as pd
from sklearn.compose import make_column_transformer
from sklearn.dummy import DummyClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

warnings.filterwarnings("ignore", message="Unknown solver options")  # 일부 scipy 버전의 무해한 경고

BASE = Path(__file__).resolve().parent
DATA = BASE / "data" / "clean.csv"
RES = BASE / "results"
SEED = 42

CAT = ["요일", "대여소유형"]
NUM = ["거치대수", "기온", "강수량", "풍속"]
TARGET = "대여수준"
LABELS = ["적음", "많음"]

lines = []


def out(text=""):
    """화면에 출력하고 train_log.txt에 쓸 내용도 모은다."""
    print(text)
    lines.append(str(text))


def make_pre():
    num = make_pipeline(SimpleImputer(strategy="median"), StandardScaler())
    cat = OneHotEncoder(handle_unknown="ignore")
    return make_column_transformer((num, NUM), (cat, CAT))


def main():
    if not DATA.exists():
        print("[오류] data/clean.csv가 없습니다. 먼저 python clean.py 를 실행하세요.")
        sys.exit(1)
    RES.mkdir(exist_ok=True)

    df = pd.read_csv(DATA, encoding="utf-8-sig")
    X, y = df[CAT + NUM], df[TARGET]
    out(f"데이터: {len(df)}줄 / 입력 열: {CAT + NUM}")
    out(f"정답 분포: {y.value_counts().to_dict()}")

    # 1) 분할을 먼저 한다 (층화, random_state 고정)
    idx_tr, idx_te = train_test_split(df.index, test_size=0.2, random_state=SEED, stratify=y)
    X_tr, X_te, y_tr, y_te = X.loc[idx_tr], X.loc[idx_te], y.loc[idx_tr], y.loc[idx_te]
    out(f"훈련 {len(X_tr)}줄, 테스트 {len(X_te)}줄")

    # 2) 전처리는 파이프라인 안에서 훈련 데이터로만 맞춘다
    models = {
        "기준선(최빈값)": make_pipeline(make_pre(), DummyClassifier(strategy="most_frequent")),
        "로지스틱 회귀": make_pipeline(make_pre(), LogisticRegression(max_iter=1000, random_state=SEED)),
        "결정트리(제한 없음)": make_pipeline(make_pre(), DecisionTreeClassifier(random_state=SEED)),
        "MLP(은닉층 16)": make_pipeline(make_pre(), MLPClassifier(hidden_layer_sizes=(16,), max_iter=2000,
                                                                 random_state=SEED)),
    }

    rows = []
    for name, m in models.items():
        m.fit(X_tr, y_tr)
        tr = accuracy_score(y_tr, m.predict(X_tr))
        te = accuracy_score(y_te, m.predict(X_te))
        rows.append((name, tr, te))

    out("\n[정확도 비교]")
    out(f"{'모델':<16}{'훈련':>8}{'테스트':>8}{'차이':>8}")
    for name, tr, te in rows:
        out(f"{name:<16}{tr:>8.3f}{te:>8.3f}{tr - te:>8.3f}")

    # 3) 앱에 넣을 모델: 기준선을 뺀 모델 중 테스트 정확도가 가장 높은 것
    best_name, _, best_te = max(rows[1:], key=lambda r: r[2])
    best = models[best_name]
    out(f"\n앱에 넣을 모델: {best_name} (테스트 정확도 {best_te:.3f})")

    pred = best.predict(X_te)
    cm = confusion_matrix(y_te, pred, labels=LABELS)
    out("\n[혼동행렬] 행=실제, 열=예측")
    out(f"{'':<8}{'예측 적음':>10}{'예측 많음':>10}")
    for lab, r in zip(LABELS, cm):
        out(f"{'실제 ' + lab:<8}{r[0]:>10}{r[1]:>10}")
    out(f"실제 많음 {cm[1].sum()}개 중 {cm[1][1]}개를 맞힘 (많음 재현율 {cm[1][1] / cm[1].sum():.3f})")
    out(f"실제 적음 {cm[0].sum()}개 중 {cm[0][0]}개를 맞힘 (적음 재현율 {cm[0][0] / cm[0].sum():.3f})")

    # 4) 대여소 유형별 테스트 정확도 (편향 점검용)
    out("\n[대여소 유형별 테스트 정확도]")
    te_df = df.loc[idx_te].copy()
    te_df["예측"] = pred
    for t, g in te_df.groupby("대여소유형"):
        out(f"{t}: {(g['예측'] == g[TARGET]).mean():.3f} ({len(g)}줄, 훈련 {int((X_tr['대여소유형'] == t).sum())}줄)")

    # 5) 틀린 사례 저장 (대여건수는 해석용으로만 붙인다)
    proba = best.predict_proba(X_te)[:, list(best.classes_).index("많음")]
    te_df["많음_확률"] = proba.round(3)
    wrong = te_df[te_df["예측"] != te_df[TARGET]]
    cols = ["날짜", "대여소번호"] + CAT + NUM + ["대여건수", TARGET, "예측", "많음_확률"]
    wrong[cols].to_csv(RES / "wrong_examples.csv", index=False, encoding="utf-8-sig")
    out(f"\n틀린 사례 {len(wrong)}개 → results/wrong_examples.csv")

    # 6) 모델과 훈련 데이터 범위를 함께 저장 (앱이 raw/ 없이 경고할 수 있도록)
    ranges = {c: (float(X_tr[c].min()), float(X_tr[c].max())) for c in NUM}
    joblib.dump({"model": best, "name": best_name, "ranges": ranges,
                 "categories": {c: sorted(X_tr[c].unique().tolist()) for c in CAT},
                 "test_accuracy": round(best_te, 3)}, RES / "model.joblib")
    out("모델 저장 → results/model.joblib")
    out("훈련 데이터 범위: " + ", ".join(f"{c} {lo:g}~{hi:g}" for c, (lo, hi) in ranges.items()))

    (RES / "train_log.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("화면 출력 → results/train_log.txt")


if __name__ == "__main__":
    main()
