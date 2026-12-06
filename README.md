# Deep PokerLog

**Loss AngeLess** · Neuro-Symbolic AI · University of Calabria

Giuseppe Rudi, Lorenzo Bernardini, Luca Scanga and Eugenio Ielpa

[Final presentation (PDF)](docs/slides.pdf) · [Experiment files](outputs/comparison_v1/README.md) · [BatchNorm diagnostic](scripts/README.md)

## Project goal

Given two card images, predict whether Player 1 wins, the game is a draw, or Player 2 wins. We compare a CNN baseline with a DeepProbLog model. Both train on the game outcome.

### Game rules

Hearts beat clubs, clubs beat spades, and spades beat hearts. Two cards of the same suit draw. Card ranks do not affect the outcome.

## Run the project

From the repository root:

```bash
conda env create -f environment.yml
conda activate deep-pokerlog
python -m pip install -r requirements.txt
python -m pip install -e . --no-deps
python -m deep_pokerlog --config config/example.yaml
```

**NVIDIA GPU (Windows or Linux).** Use [`requirements-cuda.txt`](requirements-cuda.txt) in place of `requirements.txt` to install the CUDA 12.8 builds. Use a compatible NVIDIA driver. With `model.device: auto`, the project uses CUDA when PyTorch detects it.

The example prepares the dataset and runs one demo. The project uses YAML to select the pipeline stages and their settings. See the commented [`config/example.yaml`](config/example.yaml) for the options.

**Experiment configs** · [Train baseline](config/train_baseline_full.yaml) · [Train DeepProbLog](config/train_deepproblog_full.yaml) · [Evaluate checkpoints](config/evaluate.yaml) · [Analyze results](config/analyze.yaml)

## Dataset

Preparation keeps the original train, validation and test splits from Kaggle. It uses hearts, clubs and spades to build ordered pairs within each split. The comparison used **30,000 training**, **6,000 validation** and **6,000 test** pairs.

## Models

**DeepProbLog** estimates each card's suit probabilities and applies the game rules to compute the outcome probabilities.

![DeepProbLog pipeline from two RGB cards through the shared CNN, suit classifier and exact inference to outcome probabilities](docs/raw/slides/assets/readme/deepproblog-pipeline.png)

**CNN baseline** encodes both cards and predicts the outcome directly.

![Baseline pipeline from two RGB cards through the shared CNN and prediction head to outcome logits](docs/raw/slides/assets/readme/baseline-pipeline.png)

## Results

DeepProbLog leads by **12.9 percentage points** on the test set at the 20% training fraction. The baseline leads at 50% and 100% and is faster to train and run. Each point is one run with seed 69, evaluated on the same 6,000 test pairs.

![Test accuracy at 20%, 50% and 100% of the training pairs for the CNN baseline and DeepProbLog](docs/raw/slides/assets/readme/accuracy_by_fraction.png)

![Six learning curves showing training and validation accuracy for both models at all three data fractions](docs/raw/slides/assets/readme/learning_curves.png)

## References

- [Cards Image Dataset – Classification (Kaggle)](https://www.kaggle.com/datasets/gpiosenka/cards-image-datasetclassification)
- [DeepProbLog: Neural Probabilistic Logic Programming (NeurIPS 2018)](https://papers.nips.cc/paper_files/paper/2018/hash/dc5d637ed5e62c36ecb73b654b05ba2a-Abstract.html)
- [DeepProbLog source code](https://github.com/ML-KULeuven/deepproblog)
