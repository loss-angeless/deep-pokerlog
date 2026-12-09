# Speech

---

## Slide 1 — Deep PokerLog

**10s**

Good morning. We are the Loss AngeLess team, and this is our project: Deep PokerLog.

## Slide 2 — The game and the task

**40s**

These are the rules of our game. We use three suits, and the result of each pair follows the table. The rank of the card does not affect the result.

Here we have two images from the training split. They form a pair with an outcome. The pair is represented as a query for DeepProbLog and as a dataset item for the baseline.

The images come from Kaggle, and we keep the original splits.

## Slide 3 — How DeepProbLog calculates the outcome

**1m**

DeepProbLog extends ProbLog with neural predicates. In our project, a CNN processes the two card images. A softmax turns its outputs into probabilities for the three suits.

The neural predicate connects these probabilities to the logic program. An exact inference engine applies the rules and calculates the probability of each game outcome.

For example, the first card has a seventy percent probability of being hearts, and the second has a sixty percent probability of being clubs. Their joint probability in this example is zero point four two. We add the probabilities of all combinations where player one wins, obtaining zero point four nine.

## Slide 4 — Two approaches to the same task

**1m**

Both approaches use the same CNN architecture. 

DeepProbLog predicts suit probabilities and uses the exact engine and game rules to calculate the outcome.

The baseline joins the card features in player order. Then a multilayer perceptron predicts the outcome directly. 

Both models learn from outcome labels. DeepProbLog uses negative log-likelihood on the outcome probability produced by the logic program. The baseline uses cross-entropy on the outcome scores produced by the MLP. Both losses encourage the model to give a higher probability to the correct result.

## Slide 5 — Experimental setup

**30s**

We trained each model using twenty, fifty and one hundred percent of the training pairs: six runs in total. Both models used the same pairs for each fraction, while validation and test remained unchanged.

We sampled the training pairs from around thirty-two million possible pairs to keep the computational cost manageable.

The run settings and evaluation metrics are shown here. Note that we used two different laptop GPUs. 

## Slide 6 — Test accuracy

**30s**

As we increase the training data, the CNN baseline improves strongly. DeepProbLog stays in a narrower range: it performs best at fifty percent, then drops at one hundred percent.
In these results, macro F-one is close to accuracy. The following slides help us explore these results.

## Slide 7 — Learning curves

**45s**

The blue row shows the baseline, and the green row shows DeepProbLog. We focus on the highlighted twenty and one hundred percent settings.

With twenty percent of the data, DeepProbLog has higher validation accuracy. As we increase the data, the baseline improves a lot. 

At fifty percent and especially at one hundred percent, the DeepProbLog validation curve shows instability. At one hundred percent, it separates strongly from the training curve.

## Slide 8 — Computational cost

**40s**

On the left, we compare the time for all training and validation epochs. The baseline is much faster. DeepProbLog takes more time as the training data grows: roughly one and a half, three and six hours.

On the right is inference time per pair. In our setup, DeepProbLog is about seventy-two times slower at inference and ten to twelve times slower for training and validation.

## Slide 9 — Outcomes and shared errors

**1m**

The first question is: which outcomes are confused? Rows are the true outcomes, columns are predictions, and the diagonal values are correct predictions.

At twenty percent, the baseline recognises draws better than wins and has a higher draw recall than DeepProbLog. DeepProbLog performs better on the two win classes. At one hundred percent, the baseline performs better across the three outcomes.

The second question concerns a test image. This two of spades appears in forty-three pairs. At twenty percent, both models are wrong on thirty-nine of them. This suggests that some images may be difficult for both models.ù

## Slide 10 — Why is DeepProbLog so slow?

**50s**

Why is our DeepProbLog system slower? For each pair, the exact solver receives a query. It grounds the rules and compiles a logical circuit called an SDD.

The CNN gives suit probabilities. The graph semiring uses them to evaluate the circuit and calculate outcome probabilities. During training, gradients pass through the differentiable evaluation back to the CNN.

This additional work, including exact logical inference, helps explain why our DeepProbLog approach is slower.

The CNN runs on the GPU, while query processing and circuit construction use the CPU. Coordinating these steps can add overhead.

## Slide 11 — Why does DeepProbLog drop at 100%?

**1m 10s**

One hypothesis is that the model is sensitive to BatchNorm statistics. During training, BatchNorm uses the mean and variance of the current group to normalise activations. It also updates statistics stored in the checkpoint.
In evaluation, BatchNorm normally uses the stored statistics. In a diagnostic using the same checkpoint and three thousand validation pairs, accuracy was about seventy percent with stored statistics and eighty-six percent with statistics from each pair.

This suggests sensitivity, but does not prove the cause of the drop. A future experiment is to train with GroupNorm. It uses statistics from each image separately, in both training and evaluation, so it may reduce this sensitivity.

## Slide 12 — Conclusions and limitations

**40s**

To conclude, our main findings are these: with less training data, DeepProbLog is more accurate. With more data, the baseline is more accurate. DeepProbLog is also slower in our experiments.

Our experiment uses one sampled training set and one seed per setting. Validation and test each reuse only one hundred and ninety-five distinct images across many pairs.

Further work could include testing GroupNorm, as mentioned before, and repeating the comparison with more seeds and more training pairs to see whether the results change.

We could also measure the possible CPU-GPU overhead in DeepProbLog. We have not measured its contribution yet.

## Slide 13 — Thank you

**10s**

Thank you for your attention. We are happy to answer your questions.

