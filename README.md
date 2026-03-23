# 🚢 Titanic Survival Prediction — Random Forest Classifier

Binary classification model to predict passenger survival on the Titanic using engineered features and a tuned Random Forest classifier.

![Python](https://img.shields.io/badge/Python-3.8+-blue)
![Scikit-learn](https://img.shields.io/badge/Scikit--learn-1.3+-orange)
![License](https://img.shields.io/badge/License-MIT-green)

## Problem Statement

Given demographic and travel information about Titanic passengers, predict whether a passenger survived (1) or not (0). This is the classic [Kaggle Titanic competition](https://www.kaggle.com/c/titanic).

## Approach

1. **Feature Engineering** — Title extraction from names, family size, age×class interaction, age/sex categories, cabin presence flag
2. **Outlier Handling** — IQR-based winsorization (1st/99th percentile)
3. **Missing Value Imputation** — Age filled by median per title group; categorical NAs filled by mode
4. **Encoding** — Label encoding for binary columns, one-hot encoding for multi-category columns
5. **Model Training** — Random Forest with GridSearchCV (5-fold CV)

## Results

| Model | Accuracy | Details |
|-------|----------|---------|
| Random Forest (default) | ~80.4% | Baseline with default hyperparameters |
| Random Forest (tuned) | **82.7%** | GridSearchCV over max_depth, max_features, n_estimators, min_samples_split |

## Engineered Features

| Feature | Description |
|---------|-------------|
| `NEW_CABIN_BOOL` | Whether cabin number is recorded |
| `NEW_FAMILY_SIZE` | SibSp + Parch + 1 |
| `NEW_AGE_PCLASS` | Age × Passenger Class (interaction) |
| `NEW_TITLE` | Title extracted from passenger name (Mr, Mrs, Miss, etc.) |
| `NEW_IS_ALONE` | Whether the passenger traveled alone |
| `NEW_AGE_CAT` | Age category: young (<18), mature (18–55), senior (56+) |
| `NEW_SEX_CAT` | Combined sex + age category |

## Tech Stack

- **Python 3.8+** — Core language
- **Pandas / NumPy** — Data manipulation
- **Scikit-learn** — Random Forest, GridSearchCV, metrics
- **Seaborn / Matplotlib** — Visualization
- **Missingno** — Missing data visualization

## Project Structure

```
Titanic_ML_Random_Forest/
├── helpers/
│   ├── __init__.py
│   ├── data_prep.py          # Outlier detection, imputation, encoding utilities
│   └── eda.py                # EDA summary and visualization functions
├── titanic_prediction_random_forest.py  # Main ML pipeline
├── requirements.txt
└── README.md
```

## Getting Started

```bash
git clone https://github.com/eboekenh/Titanic_ML_Random_Forest.git
cd Titanic_ML_Random_Forest
pip install -r requirements.txt
```

Download `train.csv` from the [Kaggle Titanic competition](https://www.kaggle.com/c/titanic/data) and place it in the project root.

```bash
python titanic_prediction_random_forest.py
```

## License

MIT
