# Deep PokerLog — Work plan, 17–24 November 2026

## Goal and how to run the project

By Tuesday 24 November, have reproducible training, evaluation and analysis for both systems, plus a first version of the presentation.

Use one command for every stage:

```powershell
python -m deep_pokerlog
```

The YAML configuration selects which stages to run. Internal Python files are modules with functions called by `main`. They must not require separate commands or standalone scripts.

### Proposed configuration

Add these settings to the existing configuration. Keep the project, data, model and DeepProbLog settings. This is a plan to implement, not a list of features already available.

```yaml
pipeline:
  stages: [train]       # prepare, train, evaluate, analyze
  models: [baseline, deepproblog]

training:
  fractions: [0.2, 0.5, 1.0]
  epochs: 20
  batch_size: 32
  learning_rate: 0.001
  optimizer: adam
  checkpoint:
    selection_metric: valid_loss

evaluation:
  split: test
  batch_size: 32
  metrics: [accuracy, macro_f1]
  save_predictions: true
  measure_inference_time: true

analysis:
  plots: [learning_curves, confusion_matrix, data_efficiency, timing]
  export_tables: true

outputs:
  dir: outputs
  experiment_name: comparison_v1
```

- Run everything: `stages: [prepare, train, evaluate, analyze]`.
- Run training only: `stages: [train]`.
- Evaluate saved checkpoints: `stages: [evaluate]`.
- Rebuild plots and tables: `stages: [analyze]`.

## Person 1 — Giuseppe: training and YAML-based execution

- Update `src/deep_pokerlog/main.py` to read `pipeline.stages` and call only the selected stages. Remove the automatic demo prediction from normal startup.
- Add a pair loader for the baseline. The current code mainly builds DeepProbLog queries; the baseline needs batches of two images and an outcome label. Reuse the same CSV files and preprocessing.
- Create reproducible training subsets at 20%, 50% and 100%. Use the same examples for both systems and preferably keep outcome classes balanced. Save the selected indices. Keep validation and test sets unchanged.
- Implement functions in `training/train_baseline.py` and `training/train_deepproblog.py`. Use `CrossEntropyLoss` on baseline logits. For DeepProbLog, use `-log P(correct outcome)` and keep the gradient connected to the CNN.
- Read optimizer, batch size, epochs, seed and device from the configuration. Start each model/fraction experiment from a fresh initialization. Use outcome labels only for the main comparison.
- Compute validation loss and metrics after each epoch. Select the best checkpoint on validation data. Save weights, configuration, epoch, fraction, seed and all information needed to rebuild the model.
- Record epoch history and training time. The `analyze` stage will use these records to create plots.
- Check learning on a small subset, then check checkpoint saving and loading before running all six experiments: two systems with three training fractions.

**Deliverable:** with `train` selected in YAML, the single command trains the selected systems and saves checkpoints and logs by experiment, model, fraction and seed.

## Person 2 —  Luca: Inference and model measurement

- Implement an evaluation function called by `main` when `evaluate` is selected.
- Load model settings and weights from Giuseppe's checkpoints. For DeepProbLog, also rebuild the logic model and register image tensor sources. CNN weights alone do not run the game rules.
- Run both systems on the same test set with `eval()` and gradients disabled. Reuse `src/deep_pokerlog/models/deepproblog.py` and extend it where needed to evaluate the full dataset.
- Implement accuracy, macro-F1 and confusion matrices in `evaluation/metrics.py`. Keep the class order `player1, draw, player2`.
- Export each pair's ID, true label, predicted label and three probabilities. Save overall metrics and timing separately.
- Use the same timing protocol: same hardware and number of examples. Measure model loading separately from inference. Synchronize CUDA operations when needed.
- Connect evaluation to `main`. Check that `evaluate` runs without starting training. Show a clear error if a checkpoint is missing.

**Deliverable:** with `evaluate` selected, the program exports predictions and measurements for the chosen checkpoints. This person produces the numbers, without writing the comparison yet.

## Person 3 — Eugenio: Results comparison and experimental slides

- Agree on file formats with Giuseppe and Person 2 early, so work can start before experiments finish.
- Implement an analysis function called by `main` when `analyze` is selected. Read saved logs and results without running the CNN or ProbLog again.
- Check that comparisons use the same fraction, examples and test set, with hardware documented. Flag missing experiments or results that cannot be compared fairly.
- Generate training/validation curves, confusion matrices, accuracy and macro-F1 versus training fraction, training times and inference times.
- Export tables and figures with stable names, ready for the slides or an optional LaTeX report.
- Explain the results: differences between systems, effect of training data size, common errors and the balance between performance and cost.
- Write the experimental section and conclusions. Keep measured findings separate from possible explanations.

**Deliverable:** with `analyze` selected, the program rebuilds plots and tables from saved results. This person compares and explains the numbers produced by Person 2.

## Person 4 — Bernie: Introduction, theory, methods and documentation

- Prepare the required 8–12 slides and agree with Person 3 on space for results. An optional LaTeX report can reuse the same content.
- Describe the problem, rules, dataset, suit filtering, pair creation and data splits. Check every description against the code.
- Document the baseline and SuitClassifier: inputs, outputs, shared encoder use for the two cards within each system, and independent weights between the two systems.
- Draw the path CNN → softmax → neural predicate → rules → outcome probabilities. Explain the role of `ExactEngine`.
- Describe the agreed experiment setup: training fractions, supervision, validation, metrics and timing.
- Update the README with the single startup command, YAML options and outputs from each stage.
- Add Person 3's figures and check that the text, settings and experiments match the final code.

**Deliverable:** the first part of the presentation and clear instructions to run each stage with the same command.

## Initial coordination

- Agree on the YAML settings and output formats before implementing the stages.
- Let Giuseppe manage the first changes to `main`. Other contributors write callable functions and agree on integration points, avoiding conflicting changes to startup logic.
- Person 2 can start with an untrained checkpoint. Person 3 can develop analysis using dummy results, replacing them with real measurements before submission.
- Use validation data to select checkpoints and settings. Keep the test set for the final comparison.
- The assignment requires source code and an 8–12 slide presentation by 18 December. An 8–12 page LaTeX report is optional extra work.
