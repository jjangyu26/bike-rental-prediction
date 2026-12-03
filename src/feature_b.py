
import pandas as pd


def compare_hours(model, features, values):
    """하루 24시간의 예상 자전거 대여량 비교"""

    results = []

    for hour in range(24):
        test_values = values.copy()
        test_values[3] = hour

        df = pd.DataFrame([test_values], columns=features)
        count = max(0, round(model.predict(df)[0]))

        results.append((hour, count))

    results.sort(key=lambda x: x[1], reverse=True)

    print("\n대여량이 많은 시간대 TOP 5")
    for hour, count in results[:5]:
        print(f"{hour}시: 약 {count}대")

