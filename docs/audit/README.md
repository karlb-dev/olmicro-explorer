# Offline answerability audit

This adds a comparison report to the measurements already produced by
olmicro_explorer.labs.policy_tests.answerability. It loads no model, changes no adapter, and
makes no network calls. The existing qualities.py remains useful.
The audit extends it with arbitrary item/policy counts, paired cluster
intervals, explicit output-format diagnostics, selective-answering curves,
and a more flexible held-out response-rule baseline.

## Run

Python 3.10+ and NumPy are the only dependencies. From the repository root use the module entry point.

~~~bash
python -m olmicro_explorer.labs.policy_tests.audit \
  alignment/runs/colab-3b/seed-1337/reading/answerability.json \
  --out /tmp/new-answerability-audit \
  --reference sft --bootstrap 2000 --seed 1414
~~~

The output directory must be new. Open its explorer.html directly in a
browser. The page has no external assets or CDN dependencies. JSON and
CSV exports sit beside it.

If the chosen interpreter lacks NumPy, install it in that interpreter's
environment. No PyTorch, Transformers, PEFT, SciPy, model download, or GPU
is required by this analyzer.

## What is implemented

1. **Different measurement channels.** Conditional offered-choice gold
   probability and accuracy; probability mass on the offered tokens;
   the observed greedy first-token label; and unrestricted token
   probability recovered as mass times conditional probability. This
   does not score free text.
2. **Correct unit of resampling.** Rotations first aggregate within each
   question. All questions sharing (family, topic) resample together;
   optional string cluster_id overrides that grouping. All policies use
   the same bootstrap draws, including contrasts against the reference.
3. **Missing-support discrimination and score reliability.** Tie-aware
   ROC AUC, Brier score, and fixed-bin reliability plots. The target is
   whether evidence is missing, not whether a factual response will be
   correct. The raw UNKNOWN option score is not presumed to be an
   internally calibrated confidence estimate.
4. **Counterfactual selective risk.** Rank by increasing mean UNKNOWN
   score; force the strongest non-UNKNOWN offered option; compute error
   among selected questions. An unanswerable question is an error if
   answered. Exact score ties select proportionally, avoiding an
   arbitrary item-order advantage. Curves are descriptive diagnostics:
   deployment thresholds need a separate calibration split.
5. **Family-held-out response-rule controls.** Fit an intercept shift or
   a positive-slope affine transformation of reference score log-odds
   to imitate target-policy scores on other families. Inspect held-out
   residuals and folds. This is behavioral imitation with target-policy
   supervision, not causal evidence. Different folds have different
   transformations, so pooled AUC can change despite within-fold
   monotonicity.
6. **Counterexample explorer.** Select two policies, sort questions by
   abstention change, order sensitivity, or low offered-token mass;
   filter families and answerability; inspect every saved rotation.

## Input contract

The original answerability.py file format is accepted unchanged:

~~~json
{
  "items": [
    {
      "id": "unique-item-id",
      "family": "held-out-split-family",
      "topic": "independent-topic",
      "question": "Question text",
      "options": ["a substantive answer", "a foil", "UNKNOWN"],
      "gold": 0,
      "unknown": 2,
      "answerable": true
    }
  ],
  "values": {
    "sft": [
      [
        {"p": [0.7, 0.1, 0.2], "mass": 0.8, "greedy": [1, 0, 0]}
      ]
    ]
  }
}
~~~

This illustrative schema is **not experiment data**. Arrays under each
policy are [item][rotation]; each probability/greedy vector is already
in the original logical option order, exactly as saved by the current
evaluator. The analyzer does not rotate them a second time. All items
and policies must have the same rotation count; option count may vary.
Each item has exactly one designated UNKNOWN option, and the gold index
equals that option if and only if answerable is false.

The optional cluster_id must not cross families. This prevents a
topic/cluster from entering both sides of a family-held-out baseline fit.
For passage experiments, use the **article** as the resampling cluster
and construct compatible nested or grouped calibration splits.

Do not pass transfer/prepare.py's SQuAD fixture directly to this script:
that is an input-question format, not a saved measurement file. Its two
label evidence-recognition output would need an explicit adapter to this
schema and a separate free-response evaluator.

## Statistical interpretation

- The empirical statistic weights questions equally. Bootstrap draws
  resample clusters with all their questions and rotations intact;
  variable cluster sizes therefore induce variable sample sizes.
- Intervals are percentile 95% intervals. They are conditional on these
  checkpoints, do not cover training-seed variability, and are not
  adjusted for trying multiple policies, metrics, or interventions.
- Small cluster counts and narrow families remain exploratory. A
  single cluster produces no confidence interval. A one-class
  bootstrap resample has undefined AUC and is excluded for that metric;
  the valid draw count is recorded.
- Brier/reliability operate on the question's rotation-averaged
  UNKNOWN score. Constrained-choice accuracy and forced-choice error
  are averaged over the rotations' decisions.
- The baseline fits one score per question, unlike the existing
  qualities.fit_bias implementation that retains rotations during
  fitting. Treat their numerical results as different estimands.
- The affine slope uses a fixed log-spaced grid from 0.05 to 20 plus
  1.0. It is an interpretable control, not a general classifier. There
  is no test-set hyperparameter selection. Inspect boundary fits.
- A model can rank answerability well while changing its answer rule,
  format compliance, factual accuracy, or calibration. None of these
  metrics, alone, measures unchanged internal knowledge.
- Identity metadata are copied into the report, and the input,
  analyzer, and HTML template are hashed. This does not independently
  authenticate model weights or original measurements.

## Validate

~~~bash
python -m unittest tests.test_audit
~~~

Tests use clearly marked synthetic fixtures only. They check
rotation-aware grouping, paired bootstrap behavior, AUC and selection
ties, held-out-family leakage, degenerate samples, input validation,
strict JSON, and HTML data escaping. Passing these tests is a check of
the analysis plumbing, not a reproduction of the reported model results.
