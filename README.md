# 신용카드 고객 세그먼트 분류

데이콘 「신용카드 고객 세그먼트 분류 AI 경진대회」 개인 참가 코드.
고객의 카드 사용 데이터(회원·신용·승인매출·잔액·채널·성과정보)로 고객 세그먼트(A~E)를 분류한다. 평가지표는 Macro F1.

- **2025.03 ~ 04**: 대회 참가. 테이블별 EDA·전처리, 파생변수 설계, 베이스라인 모델
- **2025.07**: 대회 종료 후 개인적으로 고도화. class weight, 세그먼트별 후보정, Segment E(label 4) recall 보정

> 원래 Google Drive / Colab에서 작업하던 노트북을 2026.12에 git으로 옮긴 아카이브다.
> 커밋 이력은 실험 이력이 아니며, 실험 흐름은 아래 표와 폴더 순서로 정리했다.

## 핵심 아이디어

1. **소비 행동을 파생변수로 번역**: 월별 평균 결제 금액·빈도, 변화량·가속도(시계열 CV·slope), 1순위 집중도·혜택 초과 비율 등 파생변수 83개
2. **누적 feature importance 기준 변수 선택**: 누적 설명력 95%까지의 변수만 사용 (`_95`)
3. **class weight + Optuna**: CatBoost / XGBoost / LightGBM 튜닝 후 앙상블 비교
4. **다수 클래스 recall 보정**: class weight를 주자 전체의 약 80%를 차지하는 Segment E의 recall이 떨어짐 → Segment E 여부만 따로 맞히는 binary 모델을 두고, 그 확률을 base 모델의 Segment E 확률에 더해(blending) 재정규화

## 파이프라인

| 폴더 | 내용 | 시기 |
|---|---|---|
| `notebooks/01_eda` | 신용·승인매출·채널정보 EDA, 시계열 파생변수 | 2025.04 |
| `notebooks/02_preprocess` | 테이블별 전처리·파생변수 (회원, 신용, 승인매출, 잔액, 성과) | 2025.04 |
| `notebooks/03_merge` | 테이블 병합 (train / test) | 2025.04 ~ 07 |
| `notebooks/04_baseline` | 대회 당시 모델 | 2025.04 |
| `notebooks/05_class_weight` | 변수 선택(누적 중요도 95%), class weight, Optuna, CatBoost·XGBoost·LightGBM, soft/weighted voting | 2025.07 |
| `notebooks/06_post_correction` | 세그먼트별 후보정 (A, Segment 0, VIP) | 2025.07 |
| `notebooks/07_segment4` | Segment E binary 모델 + blending | 2025.07 |

## 결과

| 제출 | Public Macro F1 |
|---|---|
| 최종: Segment E blending (weight 0.5) | **0.5825** |

- blending weight는 0.2 ~ 0.8 범위로 실험했고 점수 차이는 거의 없었다 (0.8: 0.5816).
- 노트북 안의 Optuna 점수(예: Macro F1 0.9081)는 train 교차검증 값이라 리더보드 점수와 다르다.

## 실행 환경

Python, pandas, scikit-learn, CatBoost, XGBoost, LightGBM, Optuna. Colab GPU(A100·L4·T4)와 로컬에서 실행.

## 공개용으로 바꾼 것

- 데이터·모델(`.cbm`)·제출 파일 제외 (`data/README.md` 참고)
- 출력 중 원본 데이터가 보이는 표·고객 ID, 경고·설치 로그 삭제 (그래프와 점수 출력은 유지)
- 절대경로 앞부분을 `data/`로 치환. 그 외 코드는 당시 그대로
