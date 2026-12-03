
import joblib
import pandas as pd
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_PATH = BASE_DIR / "models" / "bike_model.joblib"

saved_data = joblib.load(MODEL_PATH)
model = saved_data["model"]
features = saved_data["features"]


def ask_int(message, minimum, maximum):
    while True:
        try:
            value = int(input(message))
            if minimum <= value <= maximum:
                return value
            print(f"{minimum}~{maximum} 사이로 입력하세요.")
        except ValueError:
            print("숫자로 입력하세요.")


def ask_float(message, minimum, maximum):
    while True:
        try:
            value = float(input(message))
            if minimum <= value <= maximum:
                return value
            print(f"{minimum}~{maximum} 사이로 입력하세요.")
        except ValueError:
            print("숫자로 입력하세요.")


def predict(values):
    df = pd.DataFrame([values], columns=features)
    result = model.predict(df)[0]
    return max(0, round(result))


def get_input():
    print("\n날짜와 날씨 조건을 입력하세요.")

    season = ask_int("계절 (1~4): ", 1, 4)

    year_input = ask_int("연도 (2011 또는 2012): ", 2011, 2012)
    year = year_input - 2011

    month = ask_int("월 (1~12): ", 1, 12)
    hour = ask_int("시간 (0~23): ", 0, 23)
    holiday = ask_int("공휴일 여부 (0=아니오, 1=예): ", 0, 1)
    weekday = ask_int("요일 (0=일요일, 6=토요일): ", 0, 6)
    workingday = ask_int("근무일 여부 (0=아니오, 1=예): ", 0, 1)
    weather = ask_int("날씨 (1~4): ", 1, 4)

    temp = ask_float("기온 (섭씨, 0~41도): ", 0, 41) / 41
    atemp = ask_float("체감온도 (섭씨, 0~50도): ", 0, 50) / 50
    humidity = ask_float("습도 (%, 0~100): ", 0, 100) / 100
    windspeed = ask_float("풍속 (km/h, 0~67): ", 0, 67) / 67

    return [
        season, year, month, hour, holiday,
        weekday, workingday, weather,
        temp, atemp, humidity, windspeed
    ]


def feature_a():
    print("\n[기능 1] 자전거 대여량 예측")
    values = get_input()
    print(f"\n예상 자전거 대여량: 약 {predict(values)}대")


def feature_b():
    print("\n[기능 2] 시간대별 대여량 비교")
    values = get_input()

    results = []
    for hour in range(24):
        values[3] = hour
        results.append((hour, predict(values)))

    results.sort(key=lambda x: x[1], reverse=True)

    print("\n대여량이 많은 시간대 TOP 5")
    for hour, count in results[:5]:
        print(f"{hour}시: 약 {count}대")


def feature_c():
    print("\n[기능 3] 날씨별 대여량 비교")
    values = get_input()

    weather_names = {
        1: "맑음",
        2: "안개 및 흐림",
        3: "약한 비 및 눈",
        4: "심한 악천후"
    }

    results = []
    for weather in range(1, 5):
        values[7] = weather
        results.append((weather, predict(values)))

    print("\n날씨별 예상 대여량")
    for weather, count in results:
        print(f"{weather_names[weather]}: 약 {count}대")


def main():
    while True:
        print("\n===== 자전거 대여량 예측 서비스 =====")
        print("1. 자전거 대여량 예측")
        print("2. 시간대별 대여량 비교")
        print("3. 날씨별 대여량 비교")
        print("0. 프로그램 종료")

        choice = input("\n원하는 기능을 선택하세요: ")

        if choice == "1":
            feature_a()
        elif choice == "2":
            feature_b()
        elif choice == "3":
            feature_c()
        elif choice == "0":
            print("프로그램을 종료합니다.")
            break
        else:
            print("올바른 번호를 입력하세요.")


if __name__ == "__main__":
    main()
