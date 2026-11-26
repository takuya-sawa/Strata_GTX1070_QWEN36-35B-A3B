"""Pure helpers for the GTX 1070 fan curve."""


DEFAULT_CURVE = (
    (40, 30),
    (55, 40),
    (65, 55),
    (75, 75),
    (82, 90),
    (85, 100),
)


def parse_curve(text):
    """Parse comma-separated temperature:percent points and validate safety bounds."""
    points = []
    try:
        for item in text.split(","):
            temperature, percent = item.strip().split(":")
            points.append((int(temperature.strip()), int(percent.strip())))
    except (ValueError, TypeError) as exc:
        raise ValueError("形式は 40:30,55:40 のように入力してください。") from exc

    if len(points) < 2:
        raise ValueError("カーブには2点以上必要です。")
    if any(not 30 <= temperature <= 90 for temperature, _ in points):
        raise ValueError("温度は30〜90℃の範囲で指定してください。")
    if any(not 30 <= percent <= 100 for _, percent in points):
        raise ValueError("ファン速度は30〜100%の範囲で指定してください。")
    if any(points[i][0] >= points[i + 1][0] for i in range(len(points) - 1)):
        raise ValueError("温度は低い順に重複なく並べてください。")
    if any(points[i][1] > points[i + 1][1] for i in range(len(points) - 1)):
        raise ValueError("温度が上がるほどファン速度が下がる設定にはできません。")
    if points[-1][0] > 88 or points[-1][1] != 100:
        raise ValueError("最終点は88℃以下で100%にしてください。")
    return tuple(points)


def target_for_temperature(curve, temperature):
    """Linearly interpolate the target percentage for a GPU temperature."""
    if temperature <= curve[0][0]:
        return curve[0][1]

    for (low_temp, low_percent), (high_temp, high_percent) in zip(curve, curve[1:]):
        if temperature <= high_temp:
            fraction = (temperature - low_temp) / (high_temp - low_temp)
            return round(low_percent + fraction * (high_percent - low_percent))

    return curve[-1][1]
