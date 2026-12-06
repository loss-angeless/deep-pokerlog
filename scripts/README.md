# BatchNorm diagnostic

`batchnorm_diagnostic.py` reproduces the validation diagnostic reported in [BatchNorm diagnostic](../outputs/comparison_v1/diagnostics/batchnorm_validation_seed_69/batchnorm.md). It loads the saved DeepProbLog checkpoint from the 100% run and compares two settings on the **same 3,000 validation pairs**:

1. Standard evaluation, using the BatchNorm running statistics stored in the checkpoint.
2. A diagnostic using statistics from the two cards in each pair, without updating the checkpoint's running statistics.

It does **not** train or overwrite the model. It does run new inference, because the saved training logs do not contain predictions from the second setting. The result is a diagnostic on validation, not a test score or proof of the cause of the performance gap. It does not evaluate GroupNorm.

## Run

Prepare the dataset and install the project dependencies as described in the [project README](../README.md), then run from the project root:

```bash
python scripts/batchnorm_diagnostic.py
```

The default run selects 3,000 validation rows with Python's `random.Random(69).sample`, sorts the selected row indices, and uses the 100% checkpoint selected by validation loss. It checks that the validation CSV hash matches the checkpoint, then verifies the outcome probability calculation against DeepProbLog `ExactEngine` on eight selected pairs **for both BatchNorm settings**. The calculation combines the CNN probabilities for the nine suit pairs under the game rules; the dataset contains distinct image sources within each pair.

The command writes to [`outputs/comparison_v1/diagnostics/batchnorm_validation_seed_69/`](../outputs/comparison_v1/diagnostics/batchnorm_validation_seed_69/):

- `summary.json`: settings, selected row indices, checkpoint and CSV hashes, correct counts, accuracies and solver-check difference.
- `predictions.csv`: each selected row, its true outcome and the prediction under both settings.

Running the same command again replaces these two diagnostic files. The other experiment results and checkpoints are not changed. Results can vary slightly across hardware or library versions.

Use `--count`, `--seed`, `--threads`, `--device` or `--output-dir` to change the diagnostic. For example, `python scripts/batchnorm_diagnostic.py --count 100 --device cpu` runs a smaller check and writes it to a separate, seed-and-count-specific directory. Run `python scripts/batchnorm_diagnostic.py --help` for all options.

The earlier 71.17% and 86.40% figures came from an undocumented sample; the reproducible seed-69 run gives **70.13%** and **86.03%**. The official test results remain unchanged.
