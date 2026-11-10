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

`environment.yml` creates the Conda environment. `requirements.txt` lists the Python packages. 

**Python version:** 3.11.

**PyTorch:** If you need a specific CUDA version or a CPU-only installation, follow the [official PyTorch installation instructions](https://pytorch.org/get-started/previous-versions/).

**DeepProbLog:** Version 2.1.0 uses `problog` and `pysdd`, which are installed as dependencies. Our first prototype uses **exact inference**, so we do not plan to use the optional SWI-Prolog/PySwip approximate inference setup.


## Dataset

Source: [Cards Image Dataset — Classification (Kaggle)](https://www.kaggle.com/datasets/gpiosenka/cards-image-datasetclassification)

Download the dataset and place it in:

```text
data/raw/cards/
```

The images are **not included** in this repository.

**Avoiding data leakage:** Split the original card images into **train**, **validation**, and **test** sets **before** creating pairs of cards. Then create pairs separately inside each split. This prevents the same image from appearing in both training and testing.

## Project Structure

| Path | Purpose |
|---|---|
| `config/config.yaml` | Settings for the dataset, models, training, and evaluation |
| `src/deep_pokerlog/data/` | Load card images and create image pairs |
| `src/deep_pokerlog/models/` | Suit classifier and neural baseline |
| `src/deep_pokerlog/logic/game.pl` | Neural predicates and game rules |
| `src/deep_pokerlog/training/` | Train both models |
| `src/deep_pokerlog/evaluation/` | Calculate accuracy, macro-F1, and training time |
| `scripts/` | Setup checks and helper scripts |
| `tests/` | Automated tests |
| `outputs/` | Saved models, metrics, and plots |
| `notebooks/` | Small experiments and exploration |

## Current Status

**Available:** Initial configuration files, Conda environment, dependencies, basic game rules, and logic tests.

**Still to build:** Dataset loading, card-pair generation, PyTorch models, the Python–DeepProbLog connection, training, and evaluation.

The current Python modules are starting points with TODO notes. **No models have been trained yet.**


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