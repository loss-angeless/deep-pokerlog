# Deep PokerLog — LaTeX slide plan

## Goal

Prepare 12 slides in total, including the title slide. Cover DeepProbLog theory, methods, experiments and comparison with the baseline. This fits the required 8–12 slides.

The slide folder contains a Beamer skeleton with 12 slides. This Markdown file explains the content to complete and who owns each slide. LaTeX filenames and source code use topic names only, with no contributor labels.

The slides and an optional longer report are separate documents. This plan covers the required slides. Leave missing results clearly marked: do not invent numbers or conclusions.

## Slide-by-slide outline

| No. | Title | Content | Visual | Owner |
|---|---|---|---|---|
| 1 | Deep PokerLog | Title, team members and course. Research question: how do DeepProbLog and the baseline compare when less training data is available? | Two cards and a small overview of both systems | Person 4 |
| 2 | The game and the task | Hearts beats Clubs, Clubs beats Spades, Spades beats Hearts; same suit means draw. Input: two images. Output: player1, draw, player2. Rank does not affect the outcome. | Suit cycle and one labelled card pair | Person 4 |
| 3 | Dataset and card pairs | Kaggle dataset; remove Diamonds and Jokers; split images before creating pairs; label pairs using rules; show actual image and pair counts for each split. | Sample cards and a small count table | Person 4 |
| 4 | DeepProbLog: perception and reasoning | Neural predicate as a suit distribution; rules combine distributions; exact inference; gradients flow from outcome probability to the neural parameters. Distinguish suit probabilities from outcome probabilities. | Small example of suit distributions and outcome calculation; a few rules | Person 4 |
| 5 | Approach A: CNN and game rules | Shared SuitClassifier for both cards; logits → softmax → `suit/2` → `play_game/3`; order hearts, clubs, spades; ExactEngine. Train with `-log P(correct outcome)`. | System diagram and loss formula | Person 4 |
| 6 | Approach B: neural baseline | Two images, shared encoder within the baseline, ordered concatenation, outcome classifier and cross-entropy on logits. Same encoder architecture as Approach A, but independent weights. Include a checked parameter count. | Architecture diagram that can be compared with slide 5 | Person 4 |
| 7 | Experimental setup | Two systems × 20%, 50%, 100% training data; same examples per fraction; fixed validation/test; fresh initialization; outcome supervision; actual checkpoint rule, seed, epochs and hardware. Define accuracy, macro-F1 and timing. | Six-experiment grid and key settings | Person 3; reviewed by Person 4 |
| 8 | Learning and validation | Training/validation loss curves for both systems at a stated fraction; learning progress, chosen checkpoint and possible overfitting. Explain how losses are averaged; do not rank systems by loss values alone. | Two readable curve panels with the checkpoint epoch | Person 3 |
| 9 | Performance with less training data | Test accuracy and macro-F1 for each fraction; compare systems and how the gap changes. State seed and aggregation. Show variation only if runs were repeated. | Accuracy and macro-F1 versus 20%, 50%, 100% training data | Person 3 |
| 10 | Computational cost | Training time per fraction; inference time per pair or throughput; same hardware, documented batch size and measurement scope. Separate model loading from inference. | Separate training and inference charts with units | Person 3 |
| 11 | Error analysis | Confusion matrices for the same fraction and test set; one or two wrong predictions if space allows; data limits. Outcome accuracy alone does not prove that suit names were learned correctly. | Two matrices with matching axes and normalization; sample cards if readable | Person 3 |
| 12 | Conclusions and limits | Answer the research question using results; performance/cost trade-off; limits of the evidence; one realistic next step. Add repository link and key references. | Three short conclusions linked to measured findings | Person 3; reviewed by Person 4 |

## Work split

### Berni — Problem, theory and methods: slides 1–6

- Write the introduction, game description and dataset section.
- Explain general DeepProbLog ideas in slide 4 and the project implementation in slide 5. Avoid repeating the same explanation.
- Draw consistent diagrams for both systems and check them against the code.
- Check dataset counts, architectures and parameter counts before adding them.
- Maintain the shared Beamer style, `main.tex` and preamble.
- Add sources, image credits and build instructions.
- Review slide 7 and check that conclusions match the methods.

### Eugenio — Experiments, results and discussion: slides 7–12

- Describe the setup actually used. Agree on it with Giuseppe and Person 2 before the final training runs.
- Generate figures and tables through the program's YAML-selected `analyze` stage.
- Include exported plots without copying numbers by hand.
- Write the results, timing comparison, error analysis and conclusions.
- Label figures with fraction, model, dataset/split, seed or aggregation, and units where needed.
- Separate observations from possible explanations. Do not assume DeepProbLog must perform better.
- Review wording, transitions and readability with Person 4.

Each person owns six slides. Person 3 also prepares result plots. Person 4 manages the shared layout, architecture diagrams and references.

## Folder structure

```text
docs/
  plan/
    PIANO_SLIDE.md
    piano-lavoro-17-24-novembre-2026.md
  slides/
    main.tex
    preamble.tex
    sections/          # one numbered file per slide, named by topic
    assets/
      figures/         # diagrams, card images and exported plots
      tables/          # generated LaTeX tables
```

Files from `sections/01_title.tex` to `sections/06_baseline.tex` contain slides 1–6 and belong to Person 4. Files from `sections/07_protocol.tex` to `sections/12_conclusions.tex` contain slides 7–12 and belong to Person 3. Filenames describe topics only.

Person 4 coordinates changes to the theme and main document. Build files go in `outputs/slides/`, which Git ignores. Put sources on the relevant slides. Add a BibTeX file later if needed.

## Figures and tables

- The planned `analyze` stage saves original results under `outputs/<experiment>/` and exports selected final figures to the slide assets folder. Set the export destination in YAML.
- Use vector PDF for charts and diagrams; use PNG/JPG for card images. Do not repeat the slide title inside each figure.
- Keep the final assets needed to build the slides in the repository. Leave logs, checkpoints and full predictions in `outputs/`.
- Use the same model names and colors in all figures.
- Suggested stable names: `learning_curves.pdf`, `accuracy_by_fraction.pdf`, `f1_by_fraction.pdf`, `training_time.pdf`, `inference_time.pdf`, `confusion_matrices.pdf`.
- Cite theory sources on the relevant slides. Identify the experiment behind each project plot. Do not add an extra reference slide beyond the 12-slide limit.

## Build the slides

Use a LaTeX installation with Beamer, English Babel and the standard packages in `preamble.tex`. Run these commands from the repository root:

```powershell
New-Item -ItemType Directory -Force outputs/slides | Out-Null
Push-Location docs/slides
pdflatex -interaction=nonstopmode -halt-on-error -output-directory=../../outputs/slides main.tex
pdflatex -interaction=nonstopmode -halt-on-error -output-directory=../../outputs/slides main.tex
Pop-Location
```

The output is `outputs/slides/main.pdf`. Replace all “To complete” blocks with checked content before submission. Use asset paths relative to `docs/slides/`.

## Final checks

- Exactly 12 slides, including the title slide. Do not add an extra agenda or empty closing slide.
- Do not present dummy results as real measurements.
- Clearly separate training, checkpoint selection on validation and final test evaluation.
- Keep legends and axes readable when projected. Give each slide one main purpose.
- Build LaTeX from a clean checkout using the included assets.
- Review both parts together and rehearse the talk.
