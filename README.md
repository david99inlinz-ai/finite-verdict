# Finite Verdict

Validate an entire batch of classifier scores before reporting accuracy.
A malformed last row invalidates the batch. The CLI writes a diagnostic to
stderr and leaves stdout empty so a partial result cannot look like a score.

A motivating example: six invalid probability rows became six predictions
for the first class. Two labels matched by chance, producing **33.33%
accuracy** despite unusable inputs. See [the isolated comparison](REPLAY.md).

## Run locally

The evaluator uses Python 3.11+ and its standard library. No model or network
access is required.

```sh
python finite_verdict.py example.jsonl --expect oak --expect elm --expect ash
python finite_verdict.py --fail-on-tie example.jsonl
python -m unittest test_finite_verdict
```

The first command reports 3 correct answers out of 4, one tie and prediction
counts of 3, 1 and 0 in the declared order. The second rejects the tie.
Use `-` or omit the path for standard input.

## File format

One UTF-8 JSON object per line. The first row declares the ordered classes
and whether values are logits or probabilities. Subsequent rows supply
a unique string ID, the true label and one number per class.

```jsonl
{"classes":["red","blue"],"kind":"probabilities"}
{"id":"a","label":"blue","values":[0.15,0.85]}
{"id":"b","label":"red","values":[0.70,0.30]}
```

- Class names are distinct, nonblank, case-sensitive strings. Use 2–2048
  classes. Repeat `--expect` to verify the order against an independent list.
  Without it the declared ordering is authoritative.
- Duplicate keys, unknown fields, repeated IDs, blank lines, unknown labels,
  non-numeric values, NaN and infinities are rejected. The input must have at
  least one sample. Scores may contain up to 512 significant decimal digits.
  A nonzero score must also convert to a finite nonzero Python float.
- Decimal comparisons determine the maximum directly. Logits are ranked without
  softmax. Probabilities must be in [0,1]. Their sum must differ from one by
  at most 0.000001, computed using exact rational arithmetic.
- The first maximum wins by default. `ties` counts rows with multiple maxima.
  With `--fail-on-tie`, such a row rejects the batch.
- Rows of `confusion_matrix` are true classes and columns are predicted classes.
  `support` and `predicted_counts` follow the same class list.
  `single_predicted_class` flags concentration even if the scores are finite.
  This can be legitimate in a small sample.

Exit 0 produces a complete report. Exit 1 indicates a rejected batch.
Exit 2 indicates a usage, file or UTF-8 error. Memory grows with the number
of distinct sample IDs and the square of the class count. Individual score
rows are discarded after counting.

## Library

```python
from finite_verdict import audit

with open("example.jsonl", encoding="utf-8-sig") as lines:
    report = audit(lines, expected_classes=["oak", "elm", "ash"])
assert report["accuracy"] == 0.75
```

`audit` raises `ValueError` for invalid data. It evaluates the supplied scores
only. It cannot establish label quality, model performance on other data or
whether the declared columns actually came from a given model.

[Optional upstream patch](finite-output.patch) · [MIT license](LICENSE) · [Attribution](NOTICE)
