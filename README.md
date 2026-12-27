# Anchored forecast

Many people in imaging cohorts were assessed at the scan but not in the later window that a forecast needs. The anchored forecast measures what their records add to a forecast of cognition for other people.

This repository holds the code and the source data of the article.

An imaging archive holds two kinds of record. Some scans have an assessment made two years later. Many others have an assessment made at the scan and none in the window two years later, and these are often left out when a forecast is trained. The anchored forecast is a machine-learning framework that learns from both. Leaving out either part shows what it adds to the other. It is built here from regularized regressions and tree ensembles, and again with a pretrained tabular Transformer (TabPFN).

![The anchored forecast](docs/method.png)

- A **cross-sectional model**, trained on every visit with a score, estimates current cognition from the scan. This is the anchor. It is already a forecast of the later score, made without pairing any scan with a later score.
- A **correction**, trained on the scans that have a later score, predicts how far that score lies from the anchor. It is a ridge regression on the anchor and on forecasts of supervised models.
- The **weight** λ of the correction is set by nested cross-validation, which limits a correction that the follow-up does not support.

[docs/method.md](docs/method.md) gives the details.

## Findings

<img src="docs/gains.png" width="470" alt="Reduction in error from unpaired participants and from the correction, against the number of followed participants">

The task is the Mini-Mental State Examination (MMSE) two years after amyloid PET, tested in 909 people. *Followed* participants have at least one score 548 to 913 days after a scan. *Unpaired* participants have none in this window, although some were assessed earlier or later. Values are reductions in mean squared error with 95% intervals.

| Topic | Result |
|---|---|
| Same-visit scores alone | A model trained on one visit from each of 1,286 unpaired participants gives 77% (66 to 92) of the full gain over forecasting the training mean. |
| Correction learned from follow-up | The correction, which is learned from follow-up, lowers the error by 9.1% (2.6 to 15.8) with all 1,573 followed participants. With 25 it raises it by 3.6%. |
| Unpaired participants | They help when follow-up is scarce. With 25 followed participants, adding them lowers the error by 19.6% (15.9 to 22.8), and by 27.3% (13.6 to 42.3) in AIBL and 29.7% (14.2 to 39.7) in OASIS-3. With all 1,573 the gain is 1.1% (−0.2 to 2.2). |
| Number of unpaired participants | A hundred with a score at the scan give about three-fifths of this gain: 12.3% (9.4 to 15.1) with 25 followed participants. |
| Scans and scores | The scores attached to the scans carry the gain. Scored scans alone give 19.3% (15.6 to 22.8), and scans without scores add little. When the scores are exchanged between people of the same study and tracer, the error is higher than with the correct scores in all 50 exchanges. |
| Current score as a reference | When the current score is known, that score, carried forward unchanged, is the forecast to beat. Its error is 24.7% (7.7 to 37.7) lower than that of the forecast from imaging alone. With all follow-up, an anchored forecast that starts from the score lowers it by a further 21.7% (12.4 to 30.0), and one that uses the score as an input by 22.7% (13.2 to 31.0). With 25 followed participants neither does. |
| Current score as an input | Unpaired participants then add less. The models are fitted separately for each use of the score. With 25 followed participants the gain is 19.4% (15.0 to 23.4) when the score is not used and 6.2% (−1.3 to 12.4) when it is one of the inputs, a difference of 13.2 points (9.4 to 17.9). In points squared it is 2.22 and 0.51, a difference of 1.71 (1.26 to 2.26). It is 1.1% (0.0 to 2.2) when the forecast starts from the score. In 31 of 33 other tasks the gain was also larger when the score was not used than when the forecast started from it (medians 18.0% and 1.2%), and in 30 of 33 larger than with the score as an input. |
| Current and later score | The output of the cross-sectional model can be compared with both scores of the same people. With 25 followed participants, unpaired participants raise its correlation with the current score from 0.23 to 0.40 and with the later score from 0.31 to 0.51. They lower its error by 21.2% (15.5 to 26.1) against the later score and by 4.8% (−4.2 to 12.3) against the current one, a difference of 16.4 points (10.6 to 23.4). |
| Loss of points | The forecasts recognize people who lose points in part. With 25 followed participants, unpaired participants raise the area under the curve for a loss of three points or more from 0.63 to 0.73, by 0.11 (0.07 to 0.15), when people are ranked by their forecast from imaging. Among pairs of people with the same current score and different later scores, the forecast with all follow-up puts 59.9% (56.5 to 63.3) in the right order, against 50% by chance. Where one person of a pair lost three points or more and the other did not, unpaired participants raise this share from 59.3% to 66.7% with 25 followed participants, by 7.4 points (1.5 to 12.8), and add 0.4 points (−1.6 to 2.4) with all. |
| Groups of people | With 25 followed participants, unpaired participants lower the error by 17% to 24% in every group by sex, age, race and ethnicity, and education. In people whose current score is 29 or 30 they raise it. The gain from the correction differs more between groups. |

A longitudinal forecast should therefore be compared with two simple references: a cross-sectional model trained on the same visits, and the current score carried forward. `anchored-forecast curve` reports the first by default and the second with `--use-score anchor`. A scan without an eligible score then starts from the imaging estimate. To compare the uses of the score in the same people, as the article does, evaluate only scans that have one, as [`examples/score_known.py`](examples/score_known.py) does.

Squared error gives weight to large errors, which occur in the few people with low scores. The values behind the figures and tables are in [`data/Source_Data.xlsx`](data/Source_Data.xlsx).

## Try it

```bash
git clone https://github.com/liu-xiaofeng/anchored-forecast.git
cd anchored-forecast
pip install .
anchored-forecast demo
```

The demo makes up a cohort and repeats the main experiment on it, in about half a minute on 8 cores:

```text
Synthetic cohort: 806 followed and 794 unpaired training participants, 1,222 pairs.

404 test participants, mean squared error

                    anchored,                       error lowered by (95% interval)
   people     pairs   without              cross-   unpaired
 followed      only  unpaired  anchored sectional   participants              correction
       25      4.71      4.56      3.28      3.37     28.1% (23.0 to 33.0)       2.7% (-3.5 to 7.9)
      100      3.32      3.29      3.12      3.36      5.1% (1.8 to 8.4)         6.9% (1.4 to 11.6)
      400      2.98      2.94      2.87      3.28      2.3% (0.2 to 4.3)        12.4% (4.0 to 19.5)
      806      2.86      2.83      2.81      3.20      0.8% (-0.7 to 2.3)       12.2% (3.3 to 19.8)

Trained on same-visit scores alone, the cross-sectional model reaches 84% of the gain over the training mean that all follow-up gives (77 to 94%).
```

Six short scripts repeat other analyses of the article in made-up cohorts.

| Script | Analysis |
|---|---|
| [`examples/how_many_unpaired.py`](examples/how_many_unpaired.py) | Gain by the number of unpaired participants |
| [`examples/scores_or_scans.py`](examples/scores_or_scans.py) | Scans of unpaired participants against their scores |
| [`examples/without_followup.py`](examples/without_followup.py) | Forecast from same-visit scores alone |
| [`examples/score_known.py`](examples/score_known.py) | Forecasts with a known current score |
| [`examples/loss_of_points.py`](examples/loss_of_points.py) | Recognition of people who lose points |
| [`examples/learning_methods.py`](examples/learning_methods.py) | Gain with pseudo-labels, surrogate labels, pretraining and multitask learning |

## Use your own cohort

Two tables are enough.

| File | Columns |
|---|---|
| `scans.csv` | `scan` (unique name), `person`, `date`, and one column per measurement |
| `assessments.csv` | `person`, `date`, `score` |

Measurements are matched by name, so their order can differ between files. Dates are calendar dates or numbers of days. The code finds the same-visit score of each scan (up to 180 days before it) and the pairs (an assessment 548 to 913 days after it).

**Gains in your data.** This command holds out 30% of the people and repeats the experiment of the article on the others.

```bash
anchored-forecast curve scans.csv assessments.csv --blocks uptake_ volume_
```

**Forecasts for new scans.** The output lists the anchor, the weighted correction and their sum.

```bash
anchored-forecast predict scans.csv assessments.csv new_scans.csv --blocks uptake_ volume_ --out forecasts.csv
```

`--blocks` gives the prefixes of the column names of each group of measurements, here tracer uptake and regional volume. Other scales need their range, for example `--low 0 --high 18 --worse-if-high --impairment-inputs` for the Clinical Dementia Rating sum of boxes. The last option adds two inputs that the article uses with this scale ([docs/method.md](docs/method.md)).

The same in Python:

```python
import pandas as pd
from anchored_forecast import AnchoredForecast, Cohort, Evaluation, vary_followup

def read(name):
    scans, assessments = (pd.read_csv(f'{name}_{kind}.csv') for kind in ('scans', 'assessments'))
    return Cohort.from_tables(scans, assessments, blocks=['uptake_', 'volume_'])

train, test = read('train'), read('test')

model = AnchoredForecast().fit(train)
model.weight          # weight of the correction, between 0 and 1
model.parts(test)     # anchor, correction and forecast of every scan

result = Evaluation(vary_followup(train, test, sizes=[25, 100, 400]))
result.reduction('anchored', 'anchored_without_unpaired')     # what unpaired participants add
result.reduction('anchored', 'cross_sectional')               # what the correction adds
```

The penalties were chosen for 174 regional measurements and MMSE. For very different data, choose them again by cross-validation within your training participants (`Settings` in [`model.py`](src/anchored_forecast/model.py)).

## Find your way

```text
src/anchored_forecast/
    cohort.py         two tables -> same-visit scores, pairs, followed and unpaired participants
    model.py          the anchored forecast and its nested weight
    learners.py       ridge regression, tree ensembles, principal components
    transformer.py    the same forecast with a pretrained tabular Transformer
    methods.py        pseudo-labels, surrogate labels, pretraining, multitask learning
    experiment.py     vary the number of followed or of unpaired participants, leave the rest unchanged
    evaluate.py       errors, bootstrap intervals, calibration, ordering of change, loss of points
    synthetic.py      the made-up cohort
    cli.py            the commands demo, curve and predict
examples/             one script per analysis
figures/              draw the results of the article from the source data
data/                 source data of the figures and tables
docs/                 the method, and how to obtain the data
tests/                python -m unittest discover -s tests
```

| Results of the article | Code | Main sheets of the source data | Drawn by `figures/draw.py` |
|---|---|---|---|
| The forecast from same-visit scores alone | `evaluate.py` | Cross-sectional sources, Pooled shares, Calibration, Forecast by outcome | `no_followup` |
| The two gains by the amount of follow-up | `experiment.py`, `model.py` | Pooled scores, Pooled contrasts, Unpaired minus correction, Weights, Gain by unpaired | `two_gains`, `error_by_size` |
| Scores or scans, and other learning methods | `model.py` (`sources`), `methods.py`, `transformer.py` | Scans or scores, Learning methods, Transformer (each as error and as reductions) | `what_helps` |
| The current score as a reference and as an input | `model.py` (`use_score`) | Score as a reference, Errors with the score, Errors by use of the score, Uses of the score, Estimate and both scores | `current_score` |
| Change in the score, and groups of participants | `evaluate.py` (`ordering`, `loss_auc`) | Scores now and later, Ordering by training size (by loss of points and by the score at the scan), Loss of points, Groups | `now_and_later`, `change_and_groups`, `where_followup_helps` |
| Other scales, tracers and studies | `experiment.py` | Task scores, Task contrasts, Uses of the score, tasks | `single_tasks`, `each_task` |

To redraw the figures:

```bash
pip install ".[figures]"
python figures/draw.py            # or some of them: python figures/draw.py two_gains current_score
```

## Data

The figures, the demo and the examples run from this repository alone. Repeating the analyses of the article also needs the records of the source studies. [docs/method.md](docs/method.md#from-the-package-to-the-article) says what else belongs to its data.

The scans and assessments belong to ADNI, HABS, HABS-HD, the Mayo Clinic, NACC, AIBL and OASIS, and their data-use agreements do not allow us to share them. Each study gives access on application. [docs/data.md](docs/data.md) has the links and the format of the tables. This repository contains only aggregate values and made-up people.

## License

[MIT](LICENSE). Questions and problems are welcome as [issues](https://github.com/liu-xiaofeng/anchored-forecast/issues).
