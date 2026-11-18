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


## Run project

```bash
python -m deep_pokerlog
```

Set `pipeline.stages` in `config/config.yaml` to choose what the command runs:

- `[prepare]` downloads or reuses the dataset and prepares the pair CSVs.
- `[train]` uses the prepared train and validation CSVs. Select `[baseline]`,
  `[deepproblog]` or `[baseline, deepproblog]` under `pipeline.models`.
  Choose fractions, epochs and batch size under `training`.
- `[prepare, train]` prepares the dataset and then trains the selected models.
- `[demo]` runs one DeepProbLog prediction with untrained weights using the
  prepared CSVs.

The device is configured under `model.device`. `auto` uses CUDA when available
and CPU otherwise. `training.cpu_threads` controls CPU threads when set.
Each training fraction starts with fresh weights and uses a reproducible sample
that preserves the outcome proportions. Both trainers select the same rows for
the same CSV, fraction and seed. Training evaluates the full validation split
after each epoch and saves the checkpoint with the lowest validation loss.

DeepProbLog runs an exact query for each pair and uses the negative log of the
correct outcome's probability as its loss. Gradients flow through the query to
the suit CNN. The saved weights belong to `SuitClassifier`. Rebuild the logic
model and register the image source after loading those weights for inference.

Look under `outputs/<experiment_name>/<model>/fraction_<fraction>/seed_<seed>/`
for `best.pt` (weights, configuration and metadata), `history.csv` (loss,
accuracy and timing per epoch), and `split.json` (selected row indices and CSV
hashes). Set a new `outputs.experiment_name` for each rerun to keep earlier runs.

### Full training runs

Prepare the pair CSVs once, then run each model from the repository root:

```bash
python -m deep_pokerlog --config config/train_baseline_full.yaml
python -m deep_pokerlog --config config/train_deepproblog_full.yaml
```

Each configuration trains for 20 epochs at each fraction (20%, 50%, 100%).
Both use the same pair CSVs and seed. Results go into separate model folders
under `outputs/comparison_v1/`. Run them one at a time if you want to compare
training times on the same machine. The default command uses `config/config.yaml`.

## Models

Both models use the RGB `CardEncoder` architecture in `models/encoder.py`, with
independent encoder instances. Inputs always have three channels; no grayscale
or other image conversion is added. The common convolution settings come from
`model.cnn`; `model.baseline.hidden_size` controls the baseline's hidden layer.

- `BaselineNet(image_x, image_y)` returns `(B, 3)` outcome logits in the order
  `[player1, draw, player2]`. Its encoder weights are shared between the two cards.
- `SuitClassifier(image)` returns `(B, 3)` suit logits in the order
  `[hearts, clubs, spades]`. Reuse the same classifier instance for both cards
  within the DeepProbLog system. The suit head is a single linear layer.


`environment.yml` creates the Conda environment. `requirements.txt` lists the Python packages. 

**Python version:** 3.11.

**PyTorch:** If you need a specific CUDA version or a CPU-only installation, follow the [official PyTorch installation instructions](https://pytorch.org/get-started/previous-versions/).

**DeepProbLog:** Version 2.1.0 uses `problog` and `pysdd`, which are installed as dependencies. Our first prototype uses **exact inference**, so we do not plan to use the optional SWI-Prolog/PySwip approximate inference setup.


## Dataset

Source: [Cards Image Dataset — Classification (Kaggle)](https://www.kaggle.com/datasets/gpiosenka/cards-image-datasetclassification)

Prepare the dataset by setting `pipeline.stages: [prepare]` and running
`python -m deep_pokerlog` from the project root. The preparation stage reads the Kaggle ID, paths, seed and pair counts from
`config/config.yaml`. It downloads the original files into:

```text
data/raw/cards/
```

The original images and metadata are kept unchanged. Diamonds and jokers are
ignored when selecting images for pairs. Generated CSVs are saved in
`data/processed/{train,valid,test}_pairs.csv`; images and generated CSVs are
excluded from Git. A local file manifest detects incomplete copies and avoids
copying a complete dataset again. KaggleHub maintains its own download cache.

**Avoiding data leakage:** The existing Kaggle **train**, **valid** and **test**
image splits are retained. Before generating pairs separately within each split,
the script checks that no byte-identical image occurs across splits; it stops
with an error if it finds one. No new split percentages are applied.

Each CSV contains `image_x,image_y,suit_x,suit_y,outcome`. Image paths are relative
to `data.raw_dir`, not to the CSV directory. Each split has the configured
`pairs_per_outcome` examples for each of the three outcomes. An image is never
paired with itself; ordered win pairs and unordered draw pairs are unique.

`deep_pokerlog.data.pairs.load_pair_datasets(config)` wraps these CSVs as
DeepProbLog query datasets. Each split's `to_query(i)` creates a `play_game/3`
query using numeric image terms such as `tensor(train(0))`. Each distinct image
gets one index within its split, so pairs reuse the same term when they reference
the same card. The `tensor_source` maps indices to lazily loaded, resized RGB
images. Register each source with
`model.add_tensor_source(split, datasets[split].tensor_source)`.
`data/pairs.py` reads the prepared rows and creates outcome queries;
`data/images.py` owns image loading, suit targets, and the tensor-source mapping.
Pair generation and CSV writing remain in `data/dataset.py`.

The fixed class order is defined in `src/deep_pokerlog/game.py`:
`SUITS = (hearts, clubs, spades)` and
`OUTCOMES = (player1, draw, player2)`. Models should import these constants when
mapping labels to indices. Sorted image lists and the configured seed make pair
generation reproducible for the same input files.

The old CSVs under `src/deep_pokerlog/data/pairs/` have been removed. Regenerate
them with the command above; the new columns and outcome labels follow the
shared interface. Existing datasets in the old source-code directory are not
moved or deleted automatically.

## Project Structure

| Path | Purpose |
|---|---|
| `config/config.yaml` | Settings for the dataset, models, training, and evaluation |
| `src/deep_pokerlog/data/` | Load card images, create image pairs, and build DeepProbLog queries |
| `src/deep_pokerlog/models/` | Suit classifier and neural baseline |
| `src/deep_pokerlog/logic/CardGame.pl` | Neural predicates and game rules |
| `src/deep_pokerlog/training/` | Train both models |
| `src/deep_pokerlog/evaluation/` | Calculate accuracy, macro-F1, and training time |
| `scripts/` | Setup checks and helper scripts |
| `tests/` | Automated tests |
| `outputs/` | Saved models, metrics, and plots |
| `notebooks/` | Small experiments and exploration |

## Current Status

**Available:** Dataset preparation, training and validation for both models,
checkpoint saving, and exact DeepProbLog inference.

`models/deepproblog.py` wraps the same `SuitClassifier` instance in a softmax
adapter, registers it as `suit_net` with batching enabled, and loads
`logic/CardGame.pl` with `ExactEngine`. The classifier itself still returns
logits. `predict_outcomes(model, dataset, index)` returns a differentiable tensor
in the shared `OUTCOMES` order; callers control train/eval mode and gradients.
The adapter moves image batches to the classifier's device.

**Still to build:** Final test evaluation. Integration tests cover all nine
suit combinations, split source resolution, and gradients through exact
inference into the real CNN.

## Experiments

We will train **both models** on **20%, 50%, and 100%** of the training data and compare:

- **Accuracy**
- **Macro-F1 score**
- **Training time and computational cost**

We will use the **same test set** and random seed for a fair comparison.

## References

- [DeepProbLog — Official Repository](https://github.com/ML-KULeuven/deepproblog)
- [DeepProbLog on PyPI](https://pypi.org/project/deepproblog/)
- [PyTorch — Previous Versions](https://pytorch.org/get-started/previous-versions/)
