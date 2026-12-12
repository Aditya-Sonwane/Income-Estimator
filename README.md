# Income Estimator

A machine learning web app that estimates how likely a person is to earn more than $50,000 a year, from eight simple details, using a decision tree.

The user enters age, education, work hours, employer type, marital status, occupation, and capital gains and losses in a Streamlit form and receives a probability with a plain-language label (unlikely, possible or likely). The model is trained on 45,949 adults from the 1994 US census.

![Python](https://img.shields.io/badge/python-3.9%2B-blue)
![scikit-learn](https://img.shields.io/badge/scikit--learn-decision%20tree-orange)
![Streamlit](https://img.shields.io/badge/app-Streamlit-red)

## Table of Contents

- [Features](#features)
- [Project Structure](#project-structure)
- [Installation](#installation)
- [Usage](#usage)
- [Dataset](#dataset)
- [Methodology](#methodology)
- [Results](#results)
- [Limitations](#limitations)
- [Tech Stack](#tech-stack)


## Features

- Single-page form: enter the details, press **Estimate income**, read the result. Nothing about the result is shown until the user submits.
- Probability of earning over $50,000, with a colour-coded label.
- Plain-language choices for education, occupation, employer and marital status.
- The model trains automatically on first launch if no saved model is found, and retrains if the saved model is from an older version of the code.

## Project Structure

```
income-estimator/
├── app.py                    # Streamlit application
├── train.py                  # Baselines, tuning, evaluation, saves the model
├── requirements.txt          # Python dependencies
├── src/
│   └── model.py              # Data loading, decision-tree pipeline, label mappings
├── data/
│   └── adult_income.csv      # 45,949 adults: 8 inputs and an income label
└── models/                   # Created by train.py (model.joblib, metrics.json)
```

## Installation

Requires Python 3.9 or newer.

```bash
git clone https://github.com/Aditya-Sonwane/Income-Estimator.git
cd income-estimator

python -m venv .venv
# Windows:  .venv\Scripts\activate
# Linux/macOS:  source .venv/bin/activate

pip install -r requirements.txt
```

## Usage

Train the model (about a minute), then start the app:

```bash
python train.py
streamlit run app.py
```

The app opens at `http://localhost:8501`. Running `train.py` first is optional: the app trains the model itself on first launch.

### Inputs

| Field | Values |
|---|---|
| Age | 17 – 90 years |
| Work hours per week | 1 – 99 |
| Education | 16 levels, from preschool to doctorate |
| Marital status | Never married, married, divorced, separated, widowed |
| Employer type | Private, self-employed, government |
| Occupation | 13 occupations |
| Capital gains per year | $0 – $100,000 |
| Capital losses per year | $0 – $5,000 |

### Output

| Estimated probability of earning over $50,000 | Label |
|---|---|
| Under 15% | Unlikely |
| 15% – 50% | Possible |
| 50% or more | Likely |

## Dataset

Adult (Census Income) dataset (Kohavi and Becker, 1996; UCI Machine Learning Repository), extracted from the 1994 US census database.

- 48,842 rows; 52 exact duplicates are removed.
- Rows with unknown employer type or occupation, unpaid and never-worked respondents, and the nine armed-forces rows are removed, leaving 45,949 adults. 24.8% earn more than $50,000.
- Eight columns are used. Sex, race and native country are deliberately excluded, so the model cannot base its estimate on them. The survey weight and the relationship column are also excluded.
- Employer type and marital status are grouped into broader categories.

## Methodology

1. **Split:** 80% training (36,759) / 20% test (9,190), stratified, `random_state=42`.
2. **Model:** scikit-learn `DecisionTreeClassifier`; categorical inputs are one-hot encoded.
3. **Overfitting control:** an unrestricted tree memorises its training data. Tree depth, minimum leaf size and cost-complexity pruning were searched with 5-fold stratified cross-validation, scored by ROC AUC. Among settings within 0.002 AUC of the best, the tree that fits the training data least is selected (`min_samples_leaf=10`, `ccp_alpha=0.0002`, 55 leaves).
4. **Evaluation:** the test set is used once. The final model is refit on all rows for the app.

## Results

Cross-validation on the training data:

| Model | Training accuracy | CV accuracy | CV ROC AUC |
|---|---|---|---|
| Always answer "under $50K" | 75.2% | 75.2% | 0.500 |
| Unrestricted tree | 96.2% | 81.9% | 0.780 |
| **Tuned tree** | **85.9%** | **85.5%** | **0.904** |

The unrestricted tree scores 96% on its training data but only 82% on new people. After tuning, training and cross-validated accuracy are within half a point, so the model generalises.

Test set (9,190 people):

| Metric | Value |
|---|---|
| Accuracy | 85.5% (always answering "under $50K" gives 75.2%) |
| ROC AUC | 0.905 |

How well the labels separate people:

| Label | Share of people | Actually earned over $50,000 |
|---|---|---|
| Unlikely | 56.7% | 4.4% |
| Possible | 25.2% | 32.1% |
| Likely | 18.1% | 78.7% |

## Limitations

- **Old data.** The census is from 1994, and $50,000 then is worth much more today. The model shows patterns, not current salary levels.
- **Statistical, not individual.** The result describes people with a similar profile; it says little about any one person.
- **US only.** The data covers US adults; other countries differ.
- **Excluded groups.** People with unknown occupation or employer type were removed, so the model reflects people in recognised jobs.
- **Self-reported capital gains.** Capital gain is a very strong signal (large gains almost always mean an income above $50,000), so entering a large gain dominates the result.

## Tech Stack

Python, scikit-learn, pandas, NumPy, joblib, Streamlit.


