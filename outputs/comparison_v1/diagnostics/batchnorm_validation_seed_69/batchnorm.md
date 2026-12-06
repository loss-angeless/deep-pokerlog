# BatchNorm diagnostic and experiment results

DeepProbLog performed better than the CNN baseline with 20% of the training pairs. The baseline performed better at 50% and 100%. A separate check on the 100% DeepProbLog checkpoint showed that the way BatchNorm uses statistics during training and inference has a large effect on accuracy.

## How we compared the models

We analyzed the six completed runs in `outputs/comparison_v1`. Both models trained for 20 epochs with seed 69, a batch size of 32 pairs, and an Adam learning rate of `0.001`. For each fraction, both models used exactly the same training pairs. They also shared the same validation and test sets, each with 6,000 pairs.

The baseline predicts the game outcome directly from the two card images. DeepProbLog uses a CNN to predict the suit probabilities for each card, then uses the game rules to compute the outcome probabilities. Both models trained using only the true game outcome as the target.

Each run saved its weights in `best.pt` at the epoch with the lowest validation loss. The validation values below come from the training logs. We then loaded those same checkpoints in evaluation mode and scored them on the test pairs. For DeepProbLog, we summed the probabilities of the nine possible suit combinations according to the game rules. We checked the calculation against `ExactEngine` on a sample and on predictions where the two most likely outcomes were close. [Checkpoint selection](../../../../src/deep_pokerlog/training/common.py) · [Game rules](../../../../src/deep_pokerlog/logic/CardGame.pl)

## Results

| Model | Training pairs | Best epoch | Validation loss | Validation accuracy | Test accuracy | Test macro-F1 | Training + validation time |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| CNN baseline | 20% (6,000) | 20 | 0.738 | 64.82% | 63.92% | 63.14% | 9 min 46 s |
| DeepProbLog | 20% (6,000) | 18 | 0.646 | 78.98% | **76.77%** | 76.76% | 1 h 38 min |
| CNN baseline | 50% (15,000) | 15 | 0.198 | 93.27% | **90.37%** | 90.37% | 17 min 38 s |
| DeepProbLog | 50% (15,000) | 18 | 0.381 | 85.18% | 79.58% | 79.58% | 3 h 8 min |
| CNN baseline | 100% (30,000) | 13 | 0.196 | 92.90% | **92.42%** | 92.42% | 31 min 5 s |
| DeepProbLog | 100% (30,000) | 15 | 0.730 | 71.33% | 73.38% | 73.38% | 5 h 59 min |

With 6,000 training pairs, DeepProbLog gained **12.85 percentage points** on the test set at the same data budget. Its best test score was **79.58% at 50%**. The baseline at 50% reached **90.37%**, and the baseline at 100% had the highest test accuracy at **92.42%**. DeepProbLog took about **11.5 times as long** as the baseline for the 100% run. These times cover all 20 epochs, including validation.

## Why the 100% DeepProbLog run needs a closer look

The best checkpoint came from epoch 15, when validation accuracy reached **71.33%**. From epoch 15 to epoch 20, training accuracy rose from **86.64% to 90.33%**, while validation accuracy fell to **47.78%**. By epoch 20, the model predicted a draw for **57.27%** of validation pairs. The true outcomes were balanced, with one third of the pairs ending in a draw. [Training history](../../deepproblog/fraction_1.0/seed_69/history.csv) · [Confusion matrices](../../deepproblog/fraction_1.0/seed_69/confusion.csv)

The checkpoint contains BatchNorm statistics collected during training. In standard evaluation, BatchNorm uses those stored statistics. We tested the same epoch 15 weights on 3,000 validation pairs, selected with seed 69, changing only the BatchNorm statistics used during evaluation. In the second setting, the statistics come from the two cards in the current pair. [Encoder](../../../../src/deep_pokerlog/models/encoder.py) · [Diagnostic script](../../../../scripts/batchnorm_diagnostic.py)

| Sample | Stored statistics in evaluation mode | Statistics from both cards in each pair |
| --- | ---: | ---: |
| 3,000 validation pairs, seed 69 | 2,104 / 3,000 = **70.13%** | 2,581 / 3,000 = **86.03%** |

The **15.90-point difference on this validation sample** shows sensitivity to the normalization setting; it does not establish the cause of the test performance gap. The pair-statistics setting is a diagnostic, not standard inference and not a GroupNorm experiment. The [predictions](predictions.csv) and [summary with selected indices](summary.json) are saved alongside this document. The script checks its nine-combination calculation against `ExactEngine` on eight selected pairs in both settings.

An earlier analysis reported **71.17%** and **86.40%** on a 3,000-pair validation sample, but its exact selection and detailed outputs were not recorded. The reproducible seeded results above replace those historical numbers in the presentation. Test results in the main table are unchanged and use standard evaluation mode.

## What we can conclude

On this split and seed, DeepProbLog was more accurate at the smallest data budget. The baseline was more accurate at the larger budgets and took less time to train. Validation and test each have 195 distinct card images, reused across 6,000 pairs. More seeds would show how consistently these results hold.

A focused follow-up would replace BatchNorm with GroupNorm in the suit CNN and train a new run with the same pairs and seed. GroupNorm normalizes each card on its own in both training and evaluation. This lets us test the normalization change while keeping the game rules, supervision, and parameter count the same.
