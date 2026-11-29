# ♠ Deep PokerLog ♥

**Loss Angeles** · University project in Neuro-Symbolic AI · DeepProbLog

> Two card images. One probabilistic winner.

## Project Goal

We want to build and compare two AI models. Both models receive **two card images** and predict one of three results: **Player 1 wins, Draw, or Player 2 wins**.

- **Neuro-symbolic model (DeepProbLog):** A neural network predicts the suit of each card. ProbLog rules use these predictions to determine the game result and help train the network.
- **Neural baseline:** A neural network looks at both images and predicts the result directly, without explicit logic rules.

The game uses only three suits: **hearts, clubs, and spades**. Card ranks do not matter. Diamonds and jokers are not used.

### Game Rules

- Hearts beat clubs.
- Clubs beat spades.
- Spades beat hearts.
- Two cards of the same suit result in a draw.

## Conda Environment

Run these commands from the **project root folder**:

```bash
conda env create -f environment.yml
conda activate deep-pokerlog
python -m pip install -r requirements.txt
python -m pip install -e . --no-deps
python -m pytest -q
```

### NVIDIA GPU (Windows or Linux)

Use the same Conda environment and install the project's CUDA dependencies:

```bash
conda activate deep-pokerlog
python -m pip install -r requirements-cuda.txt
python -m pip install -e . --no-deps
```

`requirements-cuda.txt` selects the official CUDA 12.8 builds of PyTorch and TorchVision. Use an NVIDIA driver compatible with CUDA 12.8. Check that PyTorch can create a tensor on the GPU before starting a long run:

```bash
python -c "import torch; assert torch.cuda.is_available(), 'CUDA is unavailable'; print(torch.cuda.get_device_name(0), torch.ones(1, device='cuda').device)"
```

Use the same training YAML files on either device. Their `model.device: auto` selects CUDA when PyTorch detects it. Set `model.device: cuda` in your run configuration if the run must use the GPU. Use a new `outputs.experiment_name` when repeating an existing experiment on a different device. The actual device and package versions are recorded in `run.json`.

## Run project

```bash
python -m deep_pokerlog --config config/example.yaml
```

Select a YAML file with `--config` and set `pipeline.stages` in that file to choose what the command runs:

- `[prepare]` downloads or reuses the dataset and prepares the pair CSVs.
- `[train]` uses the prepared train and validation CSVs. Select `[baseline]`, `[deepproblog]` or `[baseline, deepproblog]` under `pipeline.models`. Choose fractions, epochs and batch size under `training`.
- `[prepare, train]` prepares the dataset and then trains the selected models.
- `[evaluate]` loads the saved `best.pt` checkpoints and scores them on the test split without training. See [Evaluation](#evaluation).
- `[analyze]` compares the completed experiments and generates CSV summaries and plots. See [Comparative Analysis](#comparative-analysis).
- `[demo]` runs one DeepProbLog prediction with untrained weights using the prepared CSVs.

The device is configured under `model.device`. `auto` uses CUDA when available and CPU otherwise. `training.cpu_threads` controls CPU threads when set.

Each training fraction starts with fresh weights and uses a reproducible sample that preserves the outcome proportions. Both trainers select the same rows for the same CSV, fraction and seed. Training evaluates the full validation split after each epoch and saves the checkpoint with the lowest validation loss.

DeepProbLog runs an exact query for each pair and uses the negative log of the correct outcome's probability as its loss. Gradients flow through the query to the suit CNN. The saved weights belong to `SuitClassifier`. Rebuild the logic model and register the image source after loading those weights for inference.

Look under `outputs/<experiment_name>/<model>/fraction_<fraction>/seed_<seed>/` for the files below. Set a new `outputs.experiment_name` for each rerun to keep earlier runs.

| File | What it contains | What you can plot |
|---|---|---|
| `history.csv` | Per-epoch loss, accuracy, macro-F1, pair counts, train/validation time and new-best flag | Learning curves, generalization gap, validation score by fraction, training time and pairs per second |
| `batch_history.csv` | Loss and accuracy for each train and validation batch, with pair counts and cumulative pairs within the epoch | Batch curves and moving averages |
| `confusion.csv` | Actual versus predicted outcome counts by epoch and split | Confusion matrices and precision, recall and F1 per outcome |
| `run.json` | Config snapshot, model size, runtime versions, device, seed, fraction, counts and dataset hashes | Labels and context for comparisons |
| `split.json` | Selected training row indices and CSV hashes | Check that the two runs used the same examples |
| `best.pt` | Weights and metadata for the epoch with the lowest validation loss | Reload for separate test evaluation |

The training metrics describe batches as the weights change. Use validation metrics for comparisons between checkpoints. `total_train_seconds` sums training time only. Add `valid_seconds` across epochs to include validation time. Final test scores and inference timings come from the evaluation stage.

### Full training runs

Run `prepare` once to create the ordered pair CSVs, including when upgrading from the previous sampler. Keep those CSVs for both model runs. From the repository root:

```bash
python -m deep_pokerlog --config config/train_baseline_full.yaml
python -m deep_pokerlog --config config/train_deepproblog_full.yaml
```

Each configuration trains for 20 epochs at each fraction (20%, 50%, 100%). Both use the same pair CSVs and seed. Results go into separate model folders under `outputs/comparison_v1/`. Run them one at a time if you want to compare training times on the same machine.

## Evaluation

Score the six saved checkpoints of `comparison_v1` on the test pairs:

```bash
python -m deep_pokerlog --config config/evaluate_full.yaml
```

The stage needs the prepared pair CSVs (run `prepare` first on a new machine) and stops with a list of missing files if a checkpoint is absent. It also refuses to run if the test CSV differs from the one recorded in the checkpoint. The `evaluation` block of the YAML selects the split (`test` by default), the fractions to load (default `training.fractions`), the batch size, the number of warm-up batches excluded from timing, and whether to save every prediction.

Each model is rebuilt from the configuration stored in its checkpoint and run with `eval()` and gradients disabled. For DeepProbLog the suit CNN weights are loaded into a new logic model with `ExactEngine` and the test image source.

Results go to `outputs/<experiment>/<model>/fraction_<f>/seed_<seed>/evaluation/test/`:

| File | What it contains |
|---|---|
| `predictions.csv` | `pair_id` (row in the test CSV), both image paths, true and predicted outcome, `p_player1`, `p_draw`, `p_player2`, `correct` |
| `metrics.json` | Accuracy, macro-F1, per-outcome precision/recall/F1/support and the confusion matrix (rows actual, columns predicted) |
| `confusion.csv` | `actual,predicted,count` |
| `timing.json` | Data setup, model loading and inference times kept apart, timed pairs, ms per pair, pairs per second, device |

`outputs/<experiment>/evaluation_test.csv` collects one summary row per run. Rerunning one model replaces only that model's rows.

Timing protocol: the distinct test images are decoded into memory before timing, so inference excludes disk access. Model loading is timed separately. CUDA is synchronized before and after each timed section. Run all models in one command on the same machine to compare inference times.

Memory: during DeepProbLog inference ProbLog's SDD compiler briefly reserves up to about 7 GB of virtual memory (the working set stays near 1 GB). If Windows has less free commit memory, the process stops with `calloc failed in new_sdd_manager`. Close other programs, or run the two models as separate commands (`pipeline.models: [baseline]`, then `[deepproblog]`); the summary CSV keeps the rows of both. Each finished run is saved immediately.

Both models use the RGB `CardEncoder` architecture in `models/encoder.py`, with independent encoder instances. Inputs always have three channels; no grayscale or other image conversion is added. The common convolution settings come from `model.cnn`; `model.baseline.hidden_size` controls the baseline's hidden layer.

- `BaselineNet(image_x, image_y)` returns `(B, 3)` outcome logits in the order `[player1, draw, player2]`. Its encoder weights are shared between the two cards.
- `SuitClassifier(image)` returns `(B, 3)` suit logits in the order `[hearts, clubs, spades]`. Reuse the same classifier instance for both cards within the DeepProbLog system. The suit head is a single linear layer.

## Comparative Analysis

The comparative analysis processes the six completed experiments in `outputs/comparison_v1/`: both models trained with 20%, 50% and 100% of the training data. It uses the saved evaluation results and does not retrain the models or rerun inference.

Run it from the project root:

```bash
python -m deep_pokerlog --config config/analyze.yaml
```

The configuration selects the `analyze` pipeline stage and the `comparison_v1` experiment. Results are written to `outputs/comparison_v1/results/`.

### Generated CSV files

| File | Contents |
|---|---|
| `comparison_raw.csv` | Per-experiment metrics and metadata |
| `comparison_aggregated.csv` | Aggregated metrics for each model and training fraction |
| `comparison_paired.csv` | Paired model comparisons for each training fraction |
| `comparison_statistics.csv` | Descriptive comparison statistics |

### Generated plots

The analysis generates nine plots in `outputs/comparison_v1/results/plots/`:

- `performance.png`
- `loss_comparison.png`
- `performance_differences.png`
- `training_stability.png`
- `training_curves.png`
- `validation_curves.png`
- `confusion_matrices.png`
- `training_time.png`
- `inference_time.png`

### Slide figures

When `analysis.slide_figures_dir` is set, the same stage also writes compact PDF figures for the presentation. The project configuration writes them to `docs/raw/slides/assets/figures/`. They are built from the saved training histories and test evaluations:

- `learning_curves.pdf`: train and validation accuracy per epoch for each model and training fraction
- `accuracy_by_fraction.pdf`: test accuracy against the number of training pairs
- `computational_cost.pdf`: training time and test inference time per pair
- `confusion_matrices.pdf`: row-normalized test confusion matrices at 20% and 100%

The [final presentation](docs/slide.pdf) is built from the LaTeX sources in
`docs/raw/slides/`. Run `latexmk -pdf main.tex` from that directory to rebuild it.

### Experimental results

Test accuracy across the three training fractions:

| Training fraction | Baseline | DeepProbLog |
|---|---:|---:|
| 20% | 63.92% | 76.77% |
| 50% | 90.37% | 79.58% |
| 100% | 92.42% | 73.38% |

DeepProbLog achieves higher accuracy with 20% of the training data, while the baseline performs better with 50% and 100%.

Training time:

| Training fraction | Baseline | DeepProbLog |
|---|---:|---:|
| 20% | 298.05 s | 3659.45 s |
| 50% | 760.31 s | 9086.84 s |
| 100% | 1557.92 s | 19174.92 s |

DeepProbLog training takes approximately 12 times longer in these runs.

Inference time per test pair:

| Training fraction | Baseline | DeepProbLog |
|---|---:|---:|
| 20% | 0.659 ms | 46.825 ms |
| 50% | 0.637 ms | 45.999 ms |
| 100% | 0.639 ms | 45.829 ms |

DeepProbLog inference takes approximately 70–73 times longer per pair.

**Timing hardware:** Training was measured on an NVIDIA RTX 5060 Laptop GPU, whereas inference was measured on an NVIDIA RTX 2060. Comparisons between models are therefore made within each phase; training and inference times should not be compared directly across phases.

**Statistical limitations:** Each model/fraction combination has one experimental run (`n = 1`). The results are descriptive: standard deviations, confidence intervals and p-values cannot establish statistical significance from these runs.

## Dependencies

`environment.yml` creates the Conda environment. `requirements.txt` lists the Python packages.

**Python version:** 3.11.

**PyTorch:** If you need a specific CUDA version or a CPU-only installation, follow the [official PyTorch installation instructions](https://pytorch.org/get-started/previous-versions/).

**DeepProbLog:** Version 2.1.0 uses `problog` and `pysdd`, which are installed as dependencies. Our implementation uses **exact inference**, so the optional SWI-Prolog/PySwip approximate inference setup is not required.

## Dataset

Source: [Cards Image Dataset — Classification (Kaggle)](https://www.kaggle.com/datasets/gpiosenka/cards-image-datasetclassification)

Prepare the dataset by setting `pipeline.stages: [prepare]` in a copy of `config/example.yaml` and passing that copy to `--config`. The preparation stage reads the Kaggle ID, paths, seed and pair counts from the selected YAML. It downloads the original files into:

```text
data/raw/cards/
```

The original images and metadata are kept unchanged. Diamonds and jokers are ignored when selecting images for pairs. Generated CSVs are saved in `data/processed/{train,valid,test}_pairs.csv`; images and generated CSVs are excluded from Git. A local file manifest detects incomplete copies and avoids copying a complete dataset again. KaggleHub maintains its own download cache.

**Avoiding data leakage:** The existing Kaggle **train**, **valid** and **test** image splits are retained. Before generating pairs separately within each split, the script checks that no byte-identical image occurs across splits; it stops with an error if it finds one. No new split percentages are applied.

Each CSV contains `image_x,image_y,suit_x,suit_y,outcome`. Image paths are relative to `data.raw_dir`. `data.pairs.counts` gives the total for each split (30,000 train, 6,000 validation and 6,000 test by default). All pairs are ordered. `A-B` and `B-A` are distinct even for a draw. An image can appear in multiple pairs. Each ordered pair appears at most once, and the two image paths must differ.

- With `data.pairs.balanced: true`, each outcome gets one third of the pairs. Counts must be multiples of three. Sampling is uniform within each outcome.
- With `data.pairs.balanced: false`, sampling is uniform across all ordered pairs and the outcome counts follow from the sample.

Both modes sample without replacement. Preparation checks capacity and reports available images by suit, possible pairs and the observed outcome counts for each split. Keep the three prepared CSVs for the duration of a comparison.

`deep_pokerlog.data.pairs.load_pair_datasets(config)` wraps these CSVs as DeepProbLog query datasets. Each split's `to_query(i)` creates a `play_game/3` query using numeric image terms such as `tensor(train(0))`. Each distinct image gets one index within its split, so pairs reuse the same term when they reference the same card. The `tensor_source` maps indices to lazily loaded, resized RGB images. Register each source with `model.add_tensor_source(split, datasets[split].tensor_source)`. `data/pairs.py` reads the prepared rows and creates outcome queries; `data/images.py` owns image loading, suit targets, and the tensor-source mapping. Pair generation and CSV writing remain in `data/dataset.py`.

The fixed class order is defined in `src/deep_pokerlog/game.py`:

`SUITS = (hearts, clubs, spades)` and `OUTCOMES = (player1, draw, player2)`.

Models should import these constants when mapping labels to indices. Sorted image lists and the configured seed make pair generation reproducible for the same input files.

The old CSVs under `src/deep_pokerlog/data/pairs/` have been removed. Regenerate them with the command above; the new columns and outcome labels follow the shared interface. Existing datasets in the old source-code directory are not moved or deleted automatically.

## Project Structure

| Path | Purpose |
|---|---|
| `config/` | YAML configurations for preparation, training, evaluation and analysis |
| `src/deep_pokerlog/data/` | Load card images, create image pairs, and build DeepProbLog queries |
| `src/deep_pokerlog/models/` | Suit classifier and neural baseline |
| `src/deep_pokerlog/logic/CardGame.pl` | Neural predicates and game rules |
| `src/deep_pokerlog/training/` | Train both models |
| `src/deep_pokerlog/evaluation/` | Evaluate checkpoints and save test predictions and timings |
| `src/deep_pokerlog/analysis/` | Compare experiments, calculate metrics and generate plots |
| `src/deep_pokerlog/scripts/` | Standalone analysis and comparison scripts |
| `tests/` | Automated tests |
| `outputs/` | Saved models, evaluation results, comparison tables and plots |
| `docs/` | Project planning and presentation materials |

## Current Status

**Available:** Dataset preparation, training and validation for both models, checkpoint saving, exact DeepProbLog inference, test evaluation and comparative analysis of the six completed experiments.

`models/deepproblog.py` wraps the same `SuitClassifier` instance in a softmax adapter, registers it as `suit_net` with batching enabled, and loads `logic/CardGame.pl` with `ExactEngine`. The classifier itself still returns logits. `predict_outcomes(model, dataset, index)` returns a differentiable tensor in the shared `OUTCOMES` order; callers control train/eval mode and gradients. The adapter moves image batches to the classifier's device.

**Evaluation:** The `evaluate` stage scores saved checkpoints on the test set. Integration tests cover all nine suit combinations, split source resolution, and gradients through exact inference into the real CNN.

**Analysis:** The `analyze` stage generates comparison CSV files and plots from the completed evaluation outputs. The full test suite currently passes: 68 tests passed, with two non-blocking warnings.

## Experiments

Both models were trained with 20%, 50% and 100% of the training data, using the same prepared pair datasets and seed (69). Each configuration was evaluated on the same test split of 6,000 pairs.

The baseline achieved test accuracies of 63.92%, 90.37% and 92.42%, respectively. DeepProbLog achieved 76.77%, 79.58% and 73.38%.

The results show that DeepProbLog performs better in the 20% setting, while the baseline performs better with larger training fractions. DeepProbLog also requires substantially more training and inference time in the measured runs.

These findings are descriptive rather than statistically conclusive because only one run was completed for each model and training fraction (`n = 1`). See [Comparative Analysis](#comparative-analysis) for the detailed tables, timing measurements and generated plots.

## References

- [DeepProbLog — Official Repository](https://github.com/ML-KULeuven/deepproblog)
- [DeepProbLog on PyPI](https://pypi.org/project/deepproblog/)
- [PyTorch — Previous Versions](https://pytorch.org/get-started/previous-versions/)
