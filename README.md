# ![Deep PokerLog | Visual recognition and probabilistic reasoning. University of Calabria, Neuro Symbolic AI Course 2026–2027. Loss AngeLess team | Giuseppe Rudi, Lorenzo Bernardini, Luca Scanga and Eugenio Ielpa.](docs/raw/readme/deep-pokerlog.png)

<p align="center">
  <a href="#setup"><strong>Setup</strong></a> &nbsp; · &nbsp;
  <a href="#results"><strong>Results</strong></a> &nbsp; · &nbsp;
  <a href="outputs/comparison_v1/README.md">Experiments</a> &nbsp; · &nbsp;
  <a href="docs/slides.pdf">Slides</a>
</p>

**Deep PokerLog** asks whether knowing the rules helps a model learn a card game from fewer examples.
Given two card images, each model predicts a win for Player 1, a draw or a win for Player 2.
We give **DeepProbLog** the rules and let a **CNN baseline** learn the outcome directly from the images.

Want to explore the experiment without installing anything? Start with the [test results](#results)
or see [where both models went wrong](#where-both-models-went-wrong).

## How Deep PokerLog works

The **two of hearts beats the king of clubs** in this game. Only the suits matter.
Hearts beat clubs, clubs beat spades, and spades beat hearts. Matching suits draw.

![Both models encode the two cards. DeepProbLog applies the rules to suit probabilities. The CNN baseline joins the card features in player order and predicts the outcome.](docs/raw/readme/architecture.png)

- **DeepProbLog** estimates three suit probabilities for each card. It applies the [game rules](src/deep_pokerlog/logic/CardGame.pl)
  to all nine suit combinations and adds up the probabilities for each outcome.
- **CNN baseline** joins the two cards’ features in player order. A small neural network then scores the three possible outcomes.

Both models learn from **game outcomes alone**. They use the same encoder architecture but train
separately. Within each model, the same encoder processes both cards.

[Card encoder](src/deep_pokerlog/models/encoder.py) ·
[DeepProbLog model](src/deep_pokerlog/models/deepproblog.py) ·
[CNN baseline](src/deep_pokerlog/models/baseline.py)

<details>
<summary>How does DeepProbLog get a 49% chance of a win for Player 1?</summary>

In the example on [slide 3](docs/slides.pdf#page=3), the first card has a 70% chance of being hearts
and the second a 60% chance of being clubs. That combination contributes 0.70 × 0.60 = 0.42.
Clubs against spades adds 0.06 and spades against hearts adds 0.01.
Together they give Player 1 a **49%** chance of winning, alongside **22%** for a draw and **29%** for Player 2.

</details>

## Setup

Install Git and Miniconda or Anaconda. Run the commands below in a terminal where `conda` is available.

### 1. Create the environment

```powershell
git clone https://github.com/loss-angeless/deep-pokerlog.git
cd deep-pokerlog
conda env create -f environment.yml
conda activate deep-pokerlog
```

[environment.yml](environment.yml) sets up Python 3.11 and pip. Run the remaining commands from the repository root.

### 2. Install the dependencies and prepare the cards

For an NVIDIA GPU on Windows or Linux, replace `requirements.txt` in the first command with
[`requirements-cuda.txt`](requirements-cuda.txt). The CUDA 12.8 build requires a compatible driver.
With `model.device: auto`, the project uses CUDA when available and falls back to the CPU.

```powershell
python -m pip install -r requirements.txt
python -m pip install -e . --no-deps
python -m deep_pokerlog --config config/example.yaml
```

The [example configuration](config/example.yaml) runs only the preparation step. It downloads the
[card images](https://www.kaggle.com/datasets/gpiosenka/cards-image-datasetclassification) through KaggleHub
and keeps the original train, validation and test splits. Within each split it samples ordered pairs
with equal numbers of wins for each player and draws.

The three CSV files in `data/processed/` contain **30,000 training pairs**, **6,000 validation pairs**
and **6,000 test pairs**. In the example below, Player 1 wins because clubs beat spades.

![The six of clubs beats the eight of spades. The same training pair becomes a DeepProbLog query and a labeled input for the CNN baseline.](docs/raw/readme/training-pair.png)

### 3. Choose a starting point

| I want to… | Start here | What I need |
| --- | --- | --- |
| Inspect the six saved runs | [Experiment files](outputs/comparison_v1/README.md) | No installation |
| Recalculate the scores | [Evaluation](#evaluation) | Prepared cards and saved checkpoints |
| Train both models | [Training](#training) | Prepared cards and a new experiment name |

### Evaluation

To score the six saved checkpoints on the same test pairs, run the [evaluation configuration](config/evaluate.yaml).
The [analysis configuration](config/analyze.yaml) regenerates the comparison tables and plots.

```powershell
python -m deep_pokerlog --config config/evaluate.yaml
python -m deep_pokerlog --config config/analyze.yaml
```

These commands update files in [`outputs/comparison_v1/`](outputs/comparison_v1/README.md).
Analysis also regenerates the slide figures. Set `analysis.slide_figures_dir: null` in
`config/analyze.yaml` to skip that export.

### Training

Choose a fresh `outputs.experiment_name` in both the [baseline](config/train_baseline_full.yaml)
and [DeepProbLog](config/train_deepproblog_full.yaml) configurations. Use that same name in the evaluation
and analysis configurations for your new runs. Training stops if the run directory already exists.

```powershell
python -m deep_pokerlog --config config/train_baseline_full.yaml
python -m deep_pokerlog --config config/train_deepproblog_full.yaml
```

Then run the [evaluation and analysis commands](#evaluation) above.

<details>
<summary>Training settings and checkpoint selection</summary>

We trained each model for 20 epochs at each training fraction, using Adam with a learning rate
of 0.001 and batches of 32 pairs. For each fraction, both models saw the same training pairs.
We kept the checkpoint with the lowest validation loss and evaluated it on the test set.

</details>

## Results

With **6,000 training pairs**, DeepProbLog led by **12.9 percentage points**.
The CNN baseline pulled ahead at 15,000 pairs and reached **92.42%** test accuracy at 30,000.

![Test accuracy by training set size. DeepProbLog leads at 20%, while the CNN baseline leads at 50% and 100%.](docs/raw/slides/assets/readme/accuracy_by_fraction.png)

### Test accuracy

| Training pairs | CNN baseline | DeepProbLog |
| --- | ---: | ---: |
| 6,000 (20%) | 63.92% | **76.77%** |
| 15,000 (50%) | **90.37%** | 79.58% |
| 30,000 (100%) | **92.42%** | 73.38% |

We evaluated each model on the same 6,000 test pairs, with **one run per setting and seed 69**.
The validation and test splits each reuse 195 distinct images. More seeds and different samples
of training pairs would help us check whether the pattern holds.

[Accuracy, macro-F1 and inference times](outputs/comparison_v1/evaluation_test.csv) ·
[Training histories and checkpoints](outputs/comparison_v1/README.md)

<details>
<summary>How long did training and inference take?</summary>

Across the six runs, training and validation took about **10–12 times as long** for DeepProbLog
as for the baseline. At 30,000 pairs, that meant nearly six hours versus 31 minutes.
Test inference took about **46 ms per pair** for DeepProbLog and **0.64 ms** for the baseline at that setting.

The CNN runs on the GPU. DeepProbLog also builds a logical circuit on the CPU and evaluates it
using the suit probabilities. During training, gradients flow back through that calculation to the CNN.

![DeepProbLog compiles the game rules into a circuit, combines them with CNN predictions and propagates gradients during training.](docs/raw/readme/inference.png)

We trained on an RTX 5060 Laptop GPU and measured inference on an RTX 2060 Laptop GPU.
The inference timings use batches of 32 pairs and exclude model loading and warm-up.

</details>

### Where both models went wrong

At 20% training data, the CNN recognized draws more often, while DeepProbLog recognized wins
more often for both players. One particular two of spades appeared in 43 test pairs.
**Both models got 39 of those pairs wrong.**

![Confusion matrices for both models at 20% and 100% training data, alongside the two of spades that appeared in 39 shared errors at 20%.](docs/raw/readme/shared-errors.png)

[Baseline predictions](outputs/comparison_v1/baseline/fraction_0.2/seed_69/evaluation/test/predictions.csv) ·
[DeepProbLog predictions](outputs/comparison_v1/deepproblog/fraction_0.2/seed_69/evaluation/test/predictions.csv)

### Why did DeepProbLog drop at 100%?

With all 30,000 training pairs, DeepProbLog’s training accuracy kept rising while validation
accuracy fluctuated. We checked whether the BatchNorm statistics affected the predictions.

![Training and validation accuracy over 20 epochs. The curves diverge most sharply for DeepProbLog with all training pairs.](docs/raw/slides/assets/readme/learning_curves.png)

On the same **3,000 validation pairs**, the same checkpoint scored **70.13%** with its stored
statistics and **86.03%** with statistics from each pair of cards. This check shows sensitivity
to BatchNorm. It does not establish what caused the drop in test accuracy.

[Diagnostic results](outputs/comparison_v1/diagnostics/batchnorm_validation_seed_69/batchnorm.md) ·
[Run the diagnostic](scripts/README.md)

## References

- [Cards Image Dataset – Classification (Kaggle)](https://www.kaggle.com/datasets/gpiosenka/cards-image-datasetclassification)
- [DeepProbLog: Neural Probabilistic Logic Programming (NeurIPS 2018)](https://papers.nips.cc/paper_files/paper/2018/hash/dc5d637ed5e62c36ecb73b654b05ba2a-Abstract.html)
- [DeepProbLog source code](https://github.com/ML-KULeuven/deepproblog)
