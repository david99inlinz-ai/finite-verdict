"""Audit one labelled stream of classifier outputs before reporting any metric."""
# MIT License. Copyright 2027 Finite Verdict contributors.
import argparse
import io
import json
import math
import sys
from collections.abc import Iterable, Sequence
from decimal import Decimal, InvalidOperation
from fractions import Fraction
from pathlib import Path

MAX_CLASSES = 2048


def _object(items):
    out = {}
    for key, value in items:
        if key in out:
            raise ValueError("duplicate JSON key")
        out[key] = value
    return out


def _number(raw: str) -> Decimal:
    value = Decimal(raw)
    if not value.is_finite() or len(value.as_tuple().digits) > 512:
        raise ValueError("nonfinite or oversized score")
    if value.is_zero():
        return Decimal(0)
    binary = float(value)
    if not math.isfinite(binary) or binary == 0:
        raise ValueError("score outside finite nonzero float range")
    return value


def _read(line: str, index: int, fields: set[str]) -> dict:
    if not isinstance(line, str):
        raise ValueError(f"line {index}: expected text")
    try:
        row = json.loads(line, object_pairs_hook=_object, parse_constant=_number,
                         parse_int=_number, parse_float=_number)
    except (ValueError, RecursionError, InvalidOperation) as exc:
        raise ValueError(f"line {index}: malformed JSON, duplicate key or invalid number") from exc
    if not isinstance(row, dict) or row.keys() != fields:
        raise ValueError(f"line {index}: expected exactly {', '.join(sorted(fields))}")
    return row


def _name(value) -> bool:
    return isinstance(value, str) and bool(value.strip())


def audit(lines: Iterable[str], *, expected_classes: Sequence[str] | None = None,
          fail_on_tie: bool = False) -> dict:
    rows = iter(lines)
    header = _read(next(rows, ""), 1, {"classes", "kind"})
    classes, kind = header["classes"], header["kind"]
    if (not isinstance(classes, list) or not 2 <= len(classes) <= MAX_CLASSES
            or not all(_name(value) for value in classes) or len(set(classes)) != len(classes)):
        raise ValueError(f"line 1: supply 2 to {MAX_CLASSES} distinct nonempty class names")
    if kind not in ("logits", "probabilities"):
        raise ValueError("line 1: kind must be logits or probabilities")
    if expected_classes is not None and (
            isinstance(expected_classes, str) or list(expected_classes) != classes):
        raise ValueError("line 1: class order differs from expected classes")

    ids = set()
    index = {name: i for i, name in enumerate(classes)}
    matrix = [[0] * len(classes) for _ in classes]
    correct = ties = 0
    for n, line in enumerate(rows, start=2):
        row = _read(line, n, {"id", "label", "values"})
        name, label, values = row["id"], row["label"], row["values"]
        if not _name(name) or name in ids:
            raise ValueError(f"line {n}: missing or duplicate sample ID")
        if not _name(label) or label not in index:
            raise ValueError(f"line {n}: unknown true label")
        if (not isinstance(values, list) or len(values) != len(classes)
                or not all(isinstance(x, Decimal) for x in values)):
            raise ValueError(f"line {n}: expected one numeric score per class")
        if kind == "probabilities":
            if any(x < 0 or x > 1 for x in values):
                raise ValueError(f"line {n}: probability outside [0,1]")
            # Sum decimal tokens as rationals so the boundary is inclusive even
            # when the result is exactly one millionth from one.
            if abs(sum(map(Fraction, values)) - 1) > Fraction(1, 1_000_000):
                raise ValueError(f"line {n}: probability sum differs from 1 by more than 0.000001")
        top = max(values)
        if values.count(top) > 1:
            ties += 1
            if fail_on_tie:
                raise ValueError(f"line {n}: tied maximum")
        predicted = values.index(top)
        actual = index[label]
        matrix[actual][predicted] += 1
        correct += int(predicted == actual)
        ids.add(name)

    if not ids:
        raise ValueError("no samples")
    support = [sum(row) for row in matrix]
    predicted_counts = [sum(column) for column in zip(*matrix)]
    return {
        "status": "ok", "kind": kind, "classes": classes, "samples": len(ids),
        "correct": correct, "accuracy": correct / len(ids), "ties": ties,
        "confusion_matrix": matrix, "support": support, "predicted_counts": predicted_counts,
        "single_predicted_class": sum(count > 0 for count in predicted_counts) == 1,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", nargs="?", default="-", help="UTF-8 JSON Lines path, or - for stdin")
    parser.add_argument("--expect", action="append", help="Expected class name, repeat in column order")
    parser.add_argument("--fail-on-tie", action="store_true", help="Reject a tied maximum")
    opts = parser.parse_args()
    try:
        if opts.input == "-":
            if isinstance(sys.stdin, io.TextIOWrapper):
                sys.stdin.reconfigure(encoding="utf-8-sig", errors="strict")
            report = audit(sys.stdin, expected_classes=opts.expect, fail_on_tie=opts.fail_on_tie)
        else:
            with Path(opts.input).open(encoding="utf-8-sig") as stream:
                report = audit(stream, expected_classes=opts.expect, fail_on_tie=opts.fail_on_tie)
    except (UnicodeError, OSError):
        print("Cannot read the input as UTF-8.", file=sys.stderr)
        return 2
    except ValueError as exc:
        print(f"Invalid batch: {exc}", file=sys.stderr)
        return 1
    print(json.dumps(report, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
