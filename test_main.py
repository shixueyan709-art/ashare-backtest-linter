import unittest

import main


class AnalyzerTests(unittest.TestCase):
    def test_detects_future_function(self) -> None:
        result = main.analyze("signal = close.shift(-1)\n")
        self.assertEqual(result.checks[0].status, "fail")
        self.assertEqual(result.checks[0].findings[0].line, 1)

    def test_detects_overfit_without_validation(self) -> None:
        source = """
for window in range(5, 20):
    optimize(window)
"""
        result = main.analyze(source)
        self.assertEqual(result.checks[1].status, "fail")

    def test_detects_zero_costs(self) -> None:
        source = "slippage = 0\ncommission = 0\n"
        result = main.analyze(source)
        self.assertEqual(result.checks[2].status, "fail")
        self.assertEqual(result.checks[3].status, "fail")

    def test_passes_nonzero_costs(self) -> None:
        source = "slippage = 0.001\ncommission = 0.0003\n"
        result = main.analyze(source)
        self.assertEqual(result.checks[2].status, "pass")
        self.assertEqual(result.checks[3].status, "pass")

    def test_detects_survivor_bias_risk(self) -> None:
        result = main.analyze("universe = stock_list()\n")
        self.assertEqual(result.checks[4].status, "warn")

    def test_detects_t1_and_limit_risk(self) -> None:
        source = "def strategy():\n    buy()\n    sell()\n"
        result = main.analyze(source)
        self.assertEqual(result.checks[5].status, "fail")
        self.assertEqual(result.checks[6].status, "fail")

    def test_detects_missing_plateau_test(self) -> None:
        result = main.analyze("grid_search(params)\n")
        self.assertEqual(result.checks[7].status, "fail")

    def test_syntax_error_is_reported(self) -> None:
        result = main.analyze("def broken(\n")
        self.assertIsNotNone(result.syntax_error)
        self.assertEqual(result.checks, [])

    def test_html_report_contains_all_checks(self) -> None:
        result = main.analyze("pass\n")
        report = main.render_html_report(result)
        self.assertIn("未来函数", report)
        self.assertIn("参数高原测试", report)


if __name__ == "__main__":
    unittest.main()
