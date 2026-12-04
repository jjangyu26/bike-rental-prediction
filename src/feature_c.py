
import pandas as pd


def compare_weather(model, features, values):
    """네 가지 날씨 조건에 따른 예상 자전거 대여량 비교"""

    weather_names = {
        1: "맑음",
        2: "안개 및 흐림",
        3: "약한 비 및 눈",
        4: "심한 악천후"
    }

    print("\n날씨별 예상 대여량")

    for weather in range(1, 5):
        test_values = values.copy()
        test_values[7] = weather

        df = pd.DataFrame([test_values], columns=features)
        count = max(0, round(model.predict(df)[0]))

        print(f"{weather_names[weather]}: 약 {count}대")
