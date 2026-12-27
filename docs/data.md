# Data

## Access to the scans and assessments

| Study | Use in the article | Access |
|---|---|---|
| ADNI | training, internal test, other scales and tracers | [adni.loni.usc.edu](https://adni.loni.usc.edu/data-samples/adni-data/) |
| HABS | training, other scales and tracers | [habs.mgh.harvard.edu](https://habs.mgh.harvard.edu/researchers/) |
| HABS-HD | training, internal test, other scales and tracers | [apps.unthealth.edu/itr](https://apps.unthealth.edu/itr/data) |
| AIBL | external test | [data.aibl.org.au](https://data.aibl.org.au/adni/) |
| OASIS-3 | external test | [sites.wustl.edu/oasisbrains](https://sites.wustl.edu/oasisbrains/home/access/) |
| Mayo Clinic Study of Aging | other scales and tracers | [ras-rdrs.mayo.edu](https://ras-rdrs.mayo.edu/) |
| NACC and SCAN | other scales and tracers | [naccdata.org](https://www.naccdata.org/data-request-process) |

## From images to measurements

1. T1-weighted MRI: bias correction (N4), rigid registration to the MNI152 template (FLIRT), skull stripping (HD-BET), segmentation into 87 regions (FastSurfer, Desikan–Killiany–Tourville atlas).
2. PET: rigid alignment and averaging of the frames, rigid registration to the T1 image.
3. For each region, mean uptake divided by that of cerebellar gray matter (87 uptake ratios), and the logarithm of the share of the region in the volume of all regions (87 volume fractions).

These 174 values per scan are the only imaging input. Any other set of regional or global measurements works in the same way.

## Tables that the code reads

`scans.csv`, one row per scan:

| Column | |
|---|---|
| `scan` | unique name of the scan |
| `person` | name of the person |
| `date` | date on which all images of the visit had been acquired, as a date or a number of days |
| `fold` | optional, cross-validation fold of the person |
| `stratum` | optional, a label such as study and tracer. Only the control with exchanged scores uses it ([method.md](method.md)) |
| other columns | measurements, without missing values |

`assessments.csv`, one row per assessment:

| Column | |
|---|---|
| `person` | name of the person, as in the first table |
| `date` | date of the assessment |
| `date_end` | optional, for an uncertain date: the last possible day, where `date` is the first |
| `score` | cognitive score |

Rows without a date or a score are left out, and a row that is listed twice counts once. Different scores of one person on one date raise an error, as do scores outside the range of the scale (0 to 30 unless `--low` and `--high`, or `scale=` in Python, say otherwise). Codes for missing scores, such as 99, have to be removed first.

Which dates go into the tables is a choice for each study. In the article, the T1 image of a visit was acquired within 90 days of the PET scan, and `date` is the PET date plus the number of days between the two, whichever came first. If the T1 image came first, this is later than both images. Where an assessment was dated only to the month, it was used if the whole month lay inside the window. To do the same, give the first and the last day of the month as `date` and `date_end`. A date in the middle of the month would let in assessments that may lie outside the window.

Columns such as age and sex are measurements unless they are named in `--covariates` (or `covariates=` in Python). Covariates have to be numeric.

`synthetic_cohort()` returns two tables in this format, which is a way to see what they look like:

```python
from anchored_forecast import synthetic_cohort
scans, assessments = synthetic_cohort(people=200)
```

The made-up cohort has the structure that the method relies on. Impairment shows in the measurements and in the current score, most people change little, and some decline faster. It imitates no real person or study, and its errors should not be compared with those of the article.

## Source data

[`data/Source_Data.xlsx`](../data/Source_Data.xlsx) holds the values shown in the figures and tables. Its first sheet explains the columns and the names of the models, which are those of the code. The workbook has aggregate values only. Counts of fewer than five participants are merged or given as "<5". The figures show these cells in one color.
