"""Compare pinned scoring blocks on numeric arrays. Never loads training data or a checkpoint."""
import argparse
from collections.abc import Callable
import hashlib
import textwrap
from pathlib import Path
from types import SimpleNamespace
from typing import TypedDict, NotRequired
import uuid

import numpy as np
import torch


class Config(TypedDict):
    mean: float
    std: float
    state_dict: dict[str, torch.Tensor]
    architecture: dict[str, int]
    class_names: NotRequired[list[str]]


class Summary(TypedDict):
    num_classes: int
    probabilities: list[list[float]]
    accuracy: float
    predictions: list[int]
    true_labels: list[int]


def bind(tree: Path) -> tuple[Callable[..., object], bool]:
    path = tree / "src/dlens/tools/_torch_backends.py"
    data = path.read_bytes().replace(b"\r\n", b"\n")
    digest = hashlib.sha256(data).hexdigest()
    fixed = digest == "0974b10ffe15bbb2089c3d5bc7fe17a982751d6224c77443dd8dc4ac96d3d3b9"
    if not fixed and digest != "291274892d069f069fd7fd57e28bd7e3d4242d3a4041183471577f5f4d1985d4":
        raise SystemExit("Unknown source revision")
    lines = data.decode().splitlines()
    norm = "\n".join(lines[343:350])
    offset = 10 if fixed else 0
    body = "\n".join(lines[813:820 + offset] + lines[826 + offset:])
    source = norm + "\n\ndef score(ckpt, dataset, x, y, model):\n" + textwrap.indent(
        textwrap.dedent(body), "    ")
    scope: dict[str, object] = dict(np=np, torch=torch, ArchitectureSpec=SimpleNamespace, InferResult=dict,
                 self=SimpleNamespace(name="stand-in"), device="cpu", uuid=uuid)
    exec(compile(source, "reviewed_score_blocks", "exec"), scope)
    score = scope["score"]
    if not callable(score):
        raise TypeError("Missing scoring block")
    return score, fixed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tree", type=Path)
    args = parser.parse_args()
    if not __debug__:
        raise SystemExit("Run without optimization so assertions are enabled")
    score, fixed = bind(args.tree)
    torch.set_num_threads(1)
    dataset = SimpleNamespace(num_classes=3, class_names=["a", "b", "c"])

    def run(mode):
        n = 257 if mode in ("late", "late_logits", "clean257") else 6
        y = np.arange(n, dtype=np.int64) % 3
        x = np.eye(3, dtype=np.float32)[y]
        config: Config = {"mean": 0.0, "std": 1.0, "state_dict": {"factor": torch.ones(1)},
                          "architecture": {"num_classes": 3}}
        if mode == "names":
            config["class_names"] = ["c", "b", "a"]
        if mode == "zero":
            config["std"] = 0.0
        if mode == "mean":
            config["mean"] = float("nan")
        if mode == "overflow":
            config["std"] = 1e-40
        if mode == "legacy":
            config["architecture"] = dict(num_classes=4)
        if mode == "state":
            config["state_dict"]["factor"] = torch.tensor([float("nan")])
        if mode == "late":
            x[-1, 0] = float("nan")

        def echo(batch):
            if mode in ("legacy", "width"):
                return torch.cat((batch, torch.zeros(len(batch), 1)), dim=1)
            if mode in ("nan", "inf", "minus_inf") or (mode == "late_logits" and len(batch) < 256):
                batch = batch.clone()
                batch[:, 0] = {"inf": float("inf"), "minus_inf": -float("inf")}.get(mode, float("nan"))
            return batch * config["state_dict"]["factor"]

        with np.errstate(invalid="ignore", over="ignore", divide="ignore"):
            raw = score(config, dataset, x, y, echo)
        if not isinstance(raw, dict) or raw.get("num_samples") != n:
            raise AssertionError("Expected a completed score for the whole batch")
        return Summary(num_classes=raw["num_classes"], probabilities=raw["probabilities"],
                       accuracy=raw["accuracy"], predictions=raw["predictions"],
                       true_labels=raw["true_labels"])

    rejected = []
    for case in ("clean", "clean257", "names", "nan", "inf", "minus_inf", "zero",
                 "mean", "state", "legacy", "width", "overflow", "late", "late_logits"):
        try:
            result = run(case)
        except FloatingPointError as exc:
            assert case == "overflow" and "overflow" in str(exc)
            rejected.append(case)
            continue
        except ValueError as exc:
            if case == "names":
                assert "class_names" in str(exc)
            else:
                assert fixed and case not in ("clean", "clean257"), (case, str(exc))
            rejected.append(case)
            continue
        assert case not in ("names", "overflow")
        if case in ("clean", "clean257"):
            assert result["accuracy"] == 1.0
            assert result["predictions"] == result["true_labels"]
        else:
            assert not fixed, case
            if case in ("nan", "inf", "zero", "mean", "state"):
                assert result["accuracy"] == 2/6 and result["predictions"] == [0] * 6
                assert np.isnan(result["probabilities"]).all()
            if case in ("width", "legacy"):
                assert result["num_classes"] == 4 and result["accuracy"] == 1.0
            if case in ("late", "late_logits"):
                assert result["accuracy"] == 256/257
                assert np.isnan(result["probabilities"][-1]).all()
            print(case, result["num_classes"], result["accuracy"])
    assert len(rejected) == (12 if fixed else 2), rejected
    assert {"overflow", "names"} <= set(rejected)
    print("patched", fixed, "clean_batches", 2, "rejected", len(rejected),
          "torch", torch.__version__, "numpy", np.__version__)


if __name__ == "__main__":
    main()
