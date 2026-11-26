import unittest

from fan_control_core import DEFAULT_CURVE, parse_curve, target_for_temperature


class FanCurveTests(unittest.TestCase):
    def test_default_curve_validates(self):
        self.assertEqual(parse_curve(",".join(f"{t}:{p}" for t, p in DEFAULT_CURVE)), DEFAULT_CURVE)

    def test_interpolates_and_clamps(self):
        self.assertEqual(target_for_temperature(DEFAULT_CURVE, 20), 30)
        self.assertEqual(target_for_temperature(DEFAULT_CURVE, 47), 35)
        self.assertEqual(target_for_temperature(DEFAULT_CURVE, 90), 100)

    def test_rejects_non_monotonic_or_unsafe_curve(self):
        with self.assertRaises(ValueError):
            parse_curve("40:50,60:40,85:100")
        with self.assertRaises(ValueError):
            parse_curve("40:20,60:50,85:100")
        with self.assertRaises(ValueError):
            parse_curve("40:30,90:90")


if __name__ == "__main__":
    unittest.main()
