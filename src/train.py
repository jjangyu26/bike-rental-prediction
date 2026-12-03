
import pandas as pd
import joblib
from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score, mean_absolute_error

# 프로젝트 경로 설정
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = BASE_DIR / "data" / "hour.csv"
MODEL_PATH = BASE_DIR / "models" / "bike_model.joblib"

# 데이터 불러오기
data = pd.read_csv(DATA_PATH)

# 예측에 사용할 입력 변수와 정답 변수
features = [
    "season", "yr", "mnth", "hr", "holiday",
    "weekday", "workingday", "weathersit",
    "temp", "atemp", "hum", "windspeed"
]

X = data[features]
y = data["cnt"]

# 학습 데이터와 테스트 데이터 분리
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# 모델 학습
model = RandomForestRegressor(
    n_estimators=30,
    max_depth=18,
    min_samples_leaf=2,
    random_state=42,
    n_jobs=-1
)

model.fit(X_train, y_train)

# 성능 평가
predictions = model.predict(X_test)

r2 = r2_score(y_test, predictions)
mae = mean_absolute_error(y_test, predictions)

print(f"R² 점수: {r2:.4f}")
print(f"평균 오차: {mae:.2f}대")

# 모델 저장 (압축하여 용량 줄이기)
joblib.dump(
    {"model": model, "features": features},
    MODEL_PATH,
    compress=3
)

# 저장된 모델 파일 크기 확인
size_mb = MODEL_PATH.stat().st_size / (1024 * 1024)
print(f"모델 파일 크기: {size_mb:.2f}MB")

if size_mb >= 10:
    print("주의: 모델 파일이 10MB 이상입니다.")
else:
    print("모델 파일 용량 확인 완료!")
