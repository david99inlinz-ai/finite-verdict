# Reproducing a misleading accuracy

[Original report](https://github.com/ML4SCI/DeepLense-AI-Scientist/issues/1365) · [Pinned scoring code](https://github.com/ML4SCI/DeepLense-AI-Scientist/blob/a23a3243d0016e86f749d4acdd31c7f825c86ae0/src/dlens/tools/_torch_backends.py#L809-L844)

The original scoring path applies softmax and argmax, then averages the
comparison with the true labels. A nonfinite row can receive a concrete
prediction. A finite reported accuracy alone does not establish valid inputs.

The harness uses the exact normalization helper (lines 344–350), name and
architecture handling (814–820), and scoring and return block (827–844)
from commit `a23a3243d0016e86f749d4acdd31c7f825c86ae0`, with corresponding offsets for the patch.
The test supplies simple in-memory records, an arithmetic stand-in and numeric
arrays. No files containing weights, training data, images or saved model
state are loaded. The entire upstream package is never imported.

## Observed with NumPy 2.4.4 and PyTorch 2.13.0+cpu

| Synthetic case | Original | Patched |
| --- | --- | --- |
| Clean 6-row and 257-row controls | Correct on both | Correct on both |
| Reordered class names or normalization overflow during conversion | Already rejected | Rejected |
| NaN or positive infinity in logits, zero standard deviation, NaN mean or NaN factor | All six predictions class 0, accuracy 2/6 | Rejected |
| Negative infinity in the first column | Accuracy 4/6 | Rejected |
| Four columns for three classes, with and without a mismatched architecture count | Accuracy 6/6 | Rejected |
| Invalid last input or last output in a 257-row batch | Accuracy 256/257 | Rejected |

The ten additional invalid cases are rejected before an aggregate is returned.
The patch validates the declared class count when available, scalar statistics,
tensor values, normalized inputs, output dimensions, logits and probabilities.
Checking every tensor adds a scan and may synchronize device work. Only the
CPU path above was exercised. Actual model construction, checkpoint loading,
real datasets, GPU execution and the full downstream evaluation pipeline
were outside this comparison.

## Replay on a disposable copy

Use Python 3.11 with NumPy and CPU PyTorch already available, Git, and a
scratch directory containing the pinned file at its original relative path
`src/dlens/tools/_torch_backends.py`. Preserve LF line endings. From this repository:

```sh
set -e
root=/path/to/disposable-tree
patch_file="$PWD/finite-output.patch"
python replay.py "$root"
git -C "$root" -c core.autocrlf=false apply --check "$patch_file"
git -C "$root" -c core.autocrlf=false apply "$patch_file"
trap 'git -C "$root" -c core.autocrlf=false apply --reverse "$patch_file"' EXIT
python replay.py "$root"
```

The script checks the complete source SHA-256 after normalizing CRLF to LF.
It refuses other revisions. The hashes below were verified again during the
local apply and reverse cycle.

- Original `291274892d069f069fd7fd57e28bd7e3d4242d3a4041183471577f5f4d1985d4`
- Patched `0974b10ffe15bbb2089c3d5bc7fe17a982751d6224c77443dd8dc4ac96d3d3b9`

This repository provides a separate example patch and evaluation tool. It
makes no claim that the upstream project has integrated these changes.
