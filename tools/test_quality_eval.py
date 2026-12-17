import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from quality_eval import evaluate
from quality_suite import QUALITY_CASES, suite_payload, validate_response


class QualityEvalTests(unittest.TestCase):
    def test_suite_has_thirty_cases_and_unique_ids(self):
        self.assertEqual(len(QUALITY_CASES), 30)
        self.assertEqual(len({case.case_id for case in QUALITY_CASES}), 30)
        self.assertEqual(len(suite_payload()), 30)

    def test_objective_validator_is_case_insensitive(self):
        case = QUALITY_CASES[0]
        self.assertEqual(validate_response(case, "The answer is 4."), (True, "expected_text_found"))

    def test_empty_and_missing_responses_fail_closed(self):
        result = evaluate({"responses": []})
        self.assertEqual(result["suite_size"], 30)
        self.assertEqual(result["passed"], 0)
        self.assertEqual(result["verdict"], "FAIL")

    def test_complete_minimal_suite_passes(self):
        responses = []
        for case in QUALITY_CASES:
            text = case.expected or "A valid concise response."
            responses.append({"id": case.case_id, "text": text})
        result = evaluate({"responses": responses})
        self.assertEqual(result["score"], 1.0)
        self.assertEqual(result["verdict"], "PASS")


if __name__ == "__main__":
    unittest.main()
