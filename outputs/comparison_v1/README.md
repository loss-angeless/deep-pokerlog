# Comparison V1

The [CNN baseline](baseline/) and [DeepProbLog](deepproblog/) each have three runs using 20%, 50% and 100% of the training pairs. Each run used seed 69 and was evaluated on the same 6,000 test pairs.

## Files in each run

| File | Contents |
| --- | --- |
| `best.pt` | Weights from the epoch with the lowest validation loss |
| `history.csv`, `batch_history.csv` | Metrics and timings per epoch, and loss and accuracy per batch |
| `confusion.csv` | Outcome counts by actual and predicted class for each epoch and split |
| `run.json`, `split.json` | Run settings, runtime, dataset hashes and selected training rows |
| `evaluation/test/predictions.csv` | Test pairs, predicted outcomes and probabilities |
| `evaluation/test/metrics.json`, `evaluation/test/confusion.csv` | Test accuracy, macro-F1, per-class scores and confusion counts |
| `evaluation/test/timing.json` | Data setup, model loading and inference timing |

## Comparison files

- [`evaluation_test.csv`](evaluation_test.csv) contains the final test scores and inference timings for all six runs.
- [`results/`](results/) contains metrics by run (`comparison_raw.csv`), summaries by model and fraction (`comparison_aggregated.csv`), paired model differences (`comparison_paired.csv`) and descriptive statistics (`comparison_statistics.csv`).
- [`results/plots/`](results/plots/) contains accuracy, loss, training stability, confusion and timing plots.
- The [BatchNorm diagnostic](diagnostics/batchnorm_validation_seed_69/batchnorm.md) explains the training curves and diagnostic results. The [diagnostic outputs](diagnostics/batchnorm_validation_seed_69/) contain its sampled pairs and predictions. Use `evaluation_test.csv` for the final test scores.

To score the saved checkpoints again, prepare the dataset first and run [`config/evaluate.yaml`](../../config/evaluate.yaml) from the repository root with `python -m deep_pokerlog --config`. Use [`config/analyze.yaml`](../../config/analyze.yaml) to regenerate the comparison from saved evaluations.
