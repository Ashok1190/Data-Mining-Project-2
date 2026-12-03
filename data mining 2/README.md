# Cardiovascular Disease Prediction

An educational comparison of Decision Tree, Gaussian Naive Bayes, K-Nearest
Neighbors (KNN), and an Artificial Neural Network (ANN) using the supplied
`cardio_train.csv` patient-record dataset.

## Setup and run

The project expects the semicolon-separated data file at `data/cardio_train.csv`.
Install dependencies and run the experiment from this folder:

```powershell
python -m pip install -r requirements.txt
python cardio_prediction.py
```

To specify alternate paths or experiment settings:

```powershell
python cardio_prediction.py --data .\data\cardio_train.csv --output .\results --test-size 0.2 --cv-folds 3 --cv-samples 10000 --seed 42
```

## Method

- Removes duplicate IDs, missing/non-numeric records, implausible measurement
  ranges, and invalid categorical codes. The ranges used are age >= 0 days,
  height 100-250 cm, weight 30-300 kg, systolic pressure 60-250 mmHg,
  diastolic pressure 30-200 mmHg, and systolic pressure greater than diastolic.
- Converts age from days to years and excludes the record ID from model inputs.
- Uses the dataset's existing binary and ordinal codes for gender, cholesterol,
  glucose, smoking, alcohol, activity, and the target.
- Uses one stratified 80/20 train-test split. Cross-validation is stratified and
  run on up to 10,000 rows from the training split to keep KNN computationally
  practical. The selected model is the one with the highest mean cross-validation
  F1-score; the test split is reserved for final evaluation.
- Scales features inside the KNN and ANN pipelines. The Decision Tree and
  Gaussian Naive Bayes use the unscaled numeric features.
- Computes permutation importance for the cross-validation-selected model on
  a stratified sample of the test set. Importance is the decrease in F1-score
  when a feature is shuffled; it describes this fitted model and is not a
  causal estimate.

## Outputs

The `results/` folder contains:

- `model_comparison.csv`: cross-validation means and standard deviations plus
  held-out Accuracy, Precision, Recall, and F1-score for all four models.
- `confusion_matrix_*.csv`: a held-out confusion matrix for each classifier.
- `feature_importance.csv`: ranked permutation importance for the selected
  model.
- `best_model.joblib`: selected fitted model and its expected feature order.
- `run_summary.txt`: selected model, key evaluation results, and cleaning counts.

## Results and comparison

The supplied file contained 70,000 rows. Cleaning removed 1,354 records with
invalid measurements, leaving 68,646 records; the target was nearly balanced
before cleaning (35,021 non-disease and 34,979 disease records). With seed 42,
the current run used a stratified 80/20 split and 3-fold CV on 10,000 rows from
the training split:

| Classifier | CV mean F1 | Test accuracy | Test precision | Test recall | Test F1 |
|---|---:|---:|---:|---:|---:|
| ANN | 0.710 | 0.726 | 0.745 | 0.677 | 0.710 |
| Decision Tree | 0.699 | 0.724 | 0.739 | 0.684 | 0.710 |
| KNN | 0.693 | 0.709 | 0.717 | 0.681 | 0.699 |
| Naive Bayes | 0.677 | 0.703 | 0.755 | 0.591 | 0.663 |

ANN had the highest mean cross-validation F1 and was selected. Decision Tree's
held-out F1 was marginally higher in this single split (0.71045 versus 0.70970),
so the results do not establish that ANN is universally superior. Naive Bayes
had the highest precision but the lowest recall, meaning its positive
predictions were comparatively selective while it missed more disease cases.
The confusion-matrix CSVs provide the underlying false-positive and
false-negative counts for each model.

Permutation importance for the selected ANN ranked systolic blood pressure
(`ap_hi`) highest by a substantial margin, followed by cholesterol and age.
This is predictive association within this dataset, not evidence that a
variable causes disease. Small or negative permutation scores can indicate
little independent contribution under this fitted model.

### Classifier trade-offs

- **Decision Tree:** Easy to explain and had the most stable cross-validation
  F1 in this run. A single tree can miss complex patterns and may change with
  different data; its test F1 was nearly tied with ANN.
- **Naive Bayes:** Fast and simple, and achieved the highest test precision.
  Its conditional-independence assumptions are restrictive, and its lower
  recall/F1 here make it less suitable when missed positive cases are costly.
- **KNN:** Simple, non-parametric, and can represent local decision boundaries.
  It requires feature scaling and retains training data for prediction; it had
  the lowest test accuracy among these four and is more computationally
  expensive as the dataset grows.
- **ANN:** Can learn nonlinear relationships and achieved the highest
  cross-validation F1 here. It is less directly interpretable, depends on
  scaling and training choices, and showed more fold-to-fold F1 variation than
  the Decision Tree in this run.

## Conceptual healthcare system

In a real, governed healthcare workflow, an authorized application would
validate incoming measurements, apply the exact preprocessing and feature
ordering, and send the record to the selected model. The output should be a
screening signal with supporting factors, uncertainty, and a referral for
clinical assessment—not an autonomous diagnosis. Deployment would require
external validation, prospective evaluation, privacy and security controls,
clinician oversight, and monitoring for performance and demographic disparities.

## Limitations

The supplied records are not a substitute for representative, clinically
validated data. Dataset artifacts, self-reported variables, measurement errors,
class imbalance in other populations, and changes in clinical practice can
limit generalization. A single random split and sampled cross-validation do not
establish clinical usefulness. Feature importance describes model behavior,
not causation. This project is for coursework and must not be used to diagnose
or guide treatment.
