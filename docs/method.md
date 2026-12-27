# The method

## Two kinds of supervision

Day 0 is the date by which all images of a visit had been acquired.

| | Definition | Used to train |
|---|---|---|
| same-visit score | latest assessment on days −180 to 0 | the cross-sectional model |
| pair | a scan with an assessment on days 548 to 913 | the correction, and all supervised models |
| followed participant | at least one scan forms a pair | |
| unpaired participant | no scan forms a pair | |

Everything is fitted with equal weight for each person, however many scans or assessments the person has. The one exception is the pretrained Transformer, which takes no weights, so that people with more visits count more in its context. Internally, scores are turned into points below the best score of the scale.

## The forecast

For a scan with measurements *x*,

$$\hat y(x) = a(x) + \lambda\,c(x).$$

**Anchor** *a*. Ridge regression (penalty 250) of the same-visit score on the measurements. It is fitted to every visit with a same-visit score, of followed and unpaired participants. Its output, used unchanged, is already a forecast of the later score (`cross_sectional`), and no pair is needed to make it.

**Correction** *c*. Ridge regression (penalty 35) of the later score minus the anchor, fitted to pairs. Its nine inputs are forecasts of a first stage:

| Inputs | Trained on |
|---|---|
| a ridge regression and a tree ensemble for each of three nested sets of measurements: none (or covariates), the first block, all blocks | pairs |
| a ridge regression on 12 principal components | pairs; the components come from the scans of everyone |
| the anchor | same-visit scores of everyone |
| the change over the two years before the scan, estimated from the scan | followed participants with an earlier score, the one nearest to day −730 among those of days −913 to −548 |

Scales on which many people have the best score, such as the Clinical Dementia Rating sum of boxes (CDR-SB), get two more inputs with `Settings(impairment_inputs=True)`, or `--impairment-inputs` on the command line. Both are ridge regressions on the measurements (penalty 250). One estimates whether any point is lost at the scan and is trained like the anchor. The other estimates whether at least one point was lost over the two years before, and is trained like the last row of the table. The article uses them in every task with the CDR-SB and in no other.

The inputs of a training pair always come from models fitted without the fold of that person. Where fewer than five people have the scores that the anchor, the prior change or an impairment input is trained on, that estimate is set to zero, which means no points lost or no change.

**Weight** *λ*. The least-squares slope of the residual on a cross-validated prediction of it, kept between 0 and 1:

$$\lambda = \min\left(1, \max\left(0, \frac{\sum_i w_i r_i \hat r_i}{\sum_i w_i \hat r_i^2}\right)\right)$$

Here *r* is the later score minus the anchor of a training pair, and *r̂* its prediction. To predict a fold, all inputs of the other pairs are computed again without that fold, and the correction is fitted to them. No model behind *r̂* has then seen the fold. Skipping this step (`nested=False`) makes the correction look better than it is, and the weight too large, when there are few pairs.

## Contribution of each kind of record

The two gains of the article come from forecasts trained on the same pairs with the same method.

| Gain | Model | Reference |
|---|---|---|
| from unpaired participants | `anchored` | `anchored_without_unpaired` |
| from the correction, which is learned from follow-up | `anchored` | `cross_sectional` |

`sources` of `AnchoredForecast` opens the routes by which unpaired participants enter:

| `sources` | Unpaired participants supply | Column |
|---|---|---|
| `all` | scans and scores | `anchored` |
| `none` | nothing | `anchored_without_unpaired` |
| `scores` | scored scans, for the cross-sectional model | `anchored_scores_only` |
| `scans` | scans without scores, for the principal components | `anchored_scans_only` |
| `shuffled` | scans, and scores exchanged between people | `anchored_shuffled_scores` |

The article exchanges scores only between people of the same study whose scored visits had the same tracers in the same order, and averages the error over 50 exchanges. A column `stratum` in the table of scans, here study and tracer, sets this limit, and `Settings(shuffle_seed=...)` gives another exchange with everything else unchanged.

`use_score` sets what is done with the current score of the person to be forecast:

| `use_score` | Current score of the person | Anchor |
|---|---|---|
| `ignore` | not used | from the scan |
| `input` | an input of the first stage and of the correction | from the scan |
| `anchor` | an input, and the starting point of the forecast where it was measured | the score itself |

The gain from unpaired participants depends mostly on whether the score is used at all. As an input, it competes with the other inputs, and its influence has to be learned from the pairs. As the anchor, it is kept unless the pairs support a correction.

## Models for comparison

| Column | Model |
|---|---|
| `supervised` | ridge regression of the later score on the first-stage forecasts that are trained on pairs only |
| `plain_average` | mean of a ridge regression and a tree ensemble fitted to the pairs |
| `direct_regression` | the later score regressed on the nine inputs of the correction, without an anchor |
| `direct_regression_free_anchor` | the same with no penalty on the coefficient of the cross-sectional estimate |
| `training_mean` | mean later score of the training pairs |
| `pseudo_labels` | the plain average assigns later scores to scans of unpaired participants, then is refitted to both |
| `surrogate_labels` | same-visit scores of unpaired participants stand in for their later scores |
| `pretraining` | coefficients shrunk toward those of the cross-sectional model |
| `multitask` | same-visit and later scores fitted jointly, with shared and separate coefficients |

When the current score is used, the correction also receives the score itself as an input, and direct regression does not. The article compares the two without the score, where their inputs are the same.

Without the current score and with a weight of one, the anchored forecast is a ridge regression of the later score on the nine inputs whose penalty pulls the coefficient of the anchor toward one. Direct regression pulls it toward zero, and the third form leaves it free.

The last four are in [`methods.py`](../src/anchored_forecast/methods.py), and each is also fitted without unpaired participants. Their one hyperparameter is chosen by cross-validation within the training pairs. For pseudo-labels and surrogate labels it is the weight of the unpaired participants, so that without them there is nothing to choose. [`transformer.py`](../src/anchored_forecast/transformer.py) puts TabPFN, a Transformer pretrained on synthetic tables, in place of the first stage.

## The experiment

`vary_followup` draws random subsets of the followed participants, keeps every unpaired participant, and removes the other followed participants altogether. Subsets are nested, so that the 25 people of a repeat are among its 50. The article uses 25, 50, 100, 200, 400 and 800 followed participants with 20 repeats, and all 1,573 once. Its forecasts that use the current score have 100 repeats.

`vary_unpaired` is its mirror image. It keeps the pairs of a fixed number of followed participants and draws random subsets of the unpaired participants with a same-visit score. The other unpaired participants leave the training data with their scans. The columns are `unpaired_0`, `unpaired_25` and so on, and `unpaired_all`. The article does this with 25, 100, 400 and all followed participants (`followed=None` for all), 25 to 800 unpaired participants and 100 repeats.

`Evaluation` averages the errors of a person over pairs and repeats, and then over people. Intervals are 95% percentile intervals from 2,000 bootstrap samples of the test participants. The same samples serve all models and sizes, which gives intervals for differences. For the analyses with 100 repeats of the followed or unpaired participants the article resamples the repeats together with the participants, as `Evaluation(table, resample_subsets=True)` does.

`ordering` compares people who start at the same score. With `loss=3` it counts only pairs in which one person lost three points or more and the other did not. `loss_auc` asks whether a forecast ranks the people who lost points above the others. Both take one row for each person. The article uses the first scan with a score and a pair, and the assessment nearest to day 730.

`Cohort.from_tables` sorts scans by person, date and name, so that the same tables always give the same forecasts.

## From the package to the article

The package takes two tables, or arrays, and fits the models described here with the settings of the article. The analyses of the article also depend on steps that belong to its data: how each study's scans and assessments were linked and which were eligible, dates known only to the month, the processing of the images, age and sex as covariates in models of single studies, the fixed division of participants into folds and test sets, and the random subsets that were drawn. These are described in its Methods and Supplementary Information. The examples and `vary_followup` draw subsets of their own. Repeating the fits of the article exactly would also need its division of participants and the order in which they entered the subsets, which refer to individual participants and are not included here.
