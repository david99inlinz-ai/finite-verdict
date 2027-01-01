import json
import unittest

from finite_verdict import audit


def header(kind="logits", classes=("A", "B")):
    return json.dumps({"classes": list(classes), "kind": kind})


def sample(key, label, values):
    return json.dumps({"id": key, "label": label, "values": values})


class FiniteVerdictTests(unittest.TestCase):
    def assert_report(self, result, count, correct, ties, matrix):
        self.assertEqual(result["status"], "ok")
        self.assertEqual(result["samples"], count)
        self.assertEqual(result["correct"], correct)
        self.assertAlmostEqual(result["accuracy"], correct / count)
        self.assertEqual(result["ties"], ties)
        self.assertEqual(result["confusion_matrix"], matrix)

    def test_multiclass_orientation_and_ties_only_at_the_maximum(self):
        lines = [
            header(classes=("A", "B", "C")),
            sample("1", "A", [0, 2, -1]), sample("2", "B", [1, 1, 5]),
            sample("3", "C", [-3, -2, -1]), sample("4", "A", [3, 3, 1]),
            sample("5", "B", [0, 2, 2]), sample("6", "C", [2, 8, 2]),
        ]
        self.assert_report(audit(iter(lines)), 6, 3, 2, [[1, 1, 0], [0, 1, 1], [0, 1, 1]])

    def test_probability_mass_inside_at_and_outside_tolerance(self):
        for low in ("0.4999991", "0.499999", "0.5", "0.500001", "0.5000009"):
            row = '{"id":"p","label":"A","values":[0.5,' + low + ']}'
            with self.subTest(second=low):
                result = audit([header("probabilities"), row])
                self.assertEqual(result["status"], "ok")
                self.assertEqual(result["samples"], 1)
        for pair in ([0.5, 0.4999989], [0.5, 0.5000011], [0, 0], [1, 1],
                     [-0.0000001, 1.0000001], [-0.05, 1], [1.05, 0]):
            with self.subTest(pair=pair), self.assertRaises(ValueError):
                audit([header("probabilities"), sample("p", "A", pair)])

    def test_probability_predictions_include_zero_and_one(self):
        lines = [header("probabilities"), sample("1", "A", [1, 0]),
                 sample("2", "A", [0, 1]), sample("3", "B", [0.5, 0.5])]
        self.assert_report(audit(lines), 3, 1, 1, [[1, 1], [1, 0]])

    def test_nonfinite_overflow_and_nonnumeric_values(self):
        bad = ("NaN", "Infinity", "-Infinity", "1e999", "-1e999", '"1"', "true", "null", "[]", "{}")
        for kind in ("logits", "probabilities"):
            for value in bad:
                for values in (f"[{value},0]", f"[0,{value}]"):
                    row = '{"id":"bad","label":"A","values":' + values + '}'
                    with self.subTest(kind=kind, values=values), self.assertRaises(ValueError):
                        audit([header(kind), row])

    def test_logits_accept_large_finite_values_of_either_sign(self):
        lines = [header(), sample("1", "B", [-1e308, 1e308]), sample("2", "A", [-3.5, -4])]
        self.assert_report(audit(lines), 2, 2, 0, [[1, 0], [0, 1]])

    def test_header_requires_exact_keys_valid_kind_and_unique_classes(self):
        invalid = [
            '{}', 'null', '[]', '{"kind":"logits"}', '{"classes":["A","B"]}',
            '{"classes":["A","B"],"kind":"logits","extra":0}',
            '{"classes":["A","B"],"kind":"logits","kind":"logits"}',
            '{"classes":["A","B"],"classes":["A","B"],"kind":"logits"}',
            header("scores"), header(classes=()), header(classes=("A",)),
            header(classes=("A", "A")), header(classes=("A", "")), header(classes=("A", 0)),
            '{"classes":"AB","kind":"logits"}',
        ]
        for first in invalid:
            with self.subTest(first=first), self.assertRaises(ValueError):
                audit([first, sample("s", "A", [1, 0])])

    def test_rows_require_exact_keys_valid_labels_and_one_value_per_class(self):
        invalid = [
            sample("s", "A", []), sample("s", "A", [1]), sample("s", "A", [1, 0, 2]),
            sample("s", "A", "10"), sample("", "A", [1, 0]), sample(3, "A", [1, 0]),
            sample("s", "unknown", [1, 0]), sample("s", 0, [1, 0]),
            '{"id":"s","id":"s","label":"A","values":[1,0]}',
            '{"id":"s","label":"A","values":[1,0],"extra":true}',
            '{"id":"s","label":"A"}', 'null', '[]', '{',
        ]
        for row in invalid:
            with self.subTest(row=row), self.assertRaises(ValueError):
                audit([header(), row])

    def test_empty_batches_and_invalid_last_line(self):
        good = sample("same", "A", [1, 0])
        for lines in ([], [header()], [header(), good, good], [header(), good, "{"],
                      [header(), good, sample("end", "B", [0])]):
            with self.subTest(lines=lines), self.assertRaises(ValueError):
                audit(iter(lines))

    def test_expected_classes_require_exact_order_and_membership(self):
        lines = [header(classes=("B", "A")), sample("one", "B", [1, 0])]
        self.assert_report(audit(lines, expected_classes=["B", "A"]), 1, 1, 0, [[1, 0], [0, 0]])
        for expectation in (["A", "B"], ["B"], ["B", "C"], ["B", "A", "C"]):
            with self.subTest(expectation=expectation), self.assertRaises(ValueError):
                audit(lines, expected_classes=expectation)

    def test_tie_policy_ignores_ties_below_the_maximum(self):
        first = header(classes=("A", "B", "C"))
        below = sample("1", "B", [-1, 0, -1])
        self.assert_report(audit([first, below], fail_on_tie=True), 1, 1, 0,
                           [[0, 0, 0], [0, 1, 0], [0, 0, 0]])
        for tied in ([8, 8, -1], [-1, 8, 8], [8, 8, 8]):
            with self.subTest(tied=tied), self.assertRaises(ValueError):
                audit([first, below, sample("2", "C", tied)], fail_on_tie=True)

    def test_first_column_collapse_is_visible_in_confusion_and_accuracy(self):
        lines = [header(classes=("A", "B", "C"))]
        for index, label in enumerate("ABBCCC"):
            lines.append(sample(str(index), label, [3, 1, 0]))
        self.assert_report(audit(lines), 6, 1, 0, [[1, 0, 0], [2, 0, 0], [3, 0, 0]])

    def test_long_single_pass_generator(self):
        size = 4097

        def lines():
            yield header() + "\n"
            for index in range(size):
                if index % 2:
                    yield sample(str(index), "B", [0, 1]) + "\n"
                else:
                    yield sample(str(index), "A", [1, 0]) + "\n"

        self.assert_report(audit(lines()), size, size, 0, [[2049, 0], [0, 2048]])


if __name__ == "__main__":
    unittest.main()
