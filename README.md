# 🚢 Titanic Survival Prediction with Random Forest

> **Classic Kaggle competition: predicting passenger survival on the Titanic using a Random Forest classifier.**

[![Python](https://img.shields.io/badge/Python-3.8+-blue.svg)](https://www.python.org/)
[![Scikit-learn](https://img.shields.io/badge/Scikit--learn-Random%20Forest-orange.svg)](https://scikit-learn.org/)
[![Kaggle](https://img.shields.io/badge/Kaggle-Competition-20BEFF.svg)](https://www.kaggle.com/c/titanic)
[![License](https://img.shields.io/badge/License-MIT-green.svg)]()

---

## 📖 About the Project

This project tackles the famous **[Kaggle Titanic: Machine Learning from Disaster](https://www.kaggle.com/c/titanic)** competition. Using passenger data (age, sex, class, fare, etc.), we build a **Random Forest** classifier to predict which passengers survived the sinking of the Titanic.

Random Forest was chosen for its robustness to overfitting, ability to handle mixed data types, and built-in feature importance — making it an excellent choice for this type of structured classification problem.

---

## 🎯 Problem Statement

**Binary classification**: Predict whether a passenger survived (`1`) or did not survive (`0`) the Titanic disaster.

---

## 📋 Key Features Used

| Feature | Description |
|---|---|
| `Pclass` | Ticket class (1st, 2nd, 3rd) |
| `Sex` | Gender of passenger |
| `Age` | Age in years |
| `SibSp` | # of siblings/spouses aboard |
| `Parch` | # of parents/children aboard |
| `Fare` | Passenger fare |
| `Embarked` | Port of embarkation (C, Q, S) |

---

## ✨ Key Features

- **Random Forest Classifier**: Ensemble method for robust predictions
- **Feature Engineering**: Title extraction from names, family size, cabin deck
- **Missing Value Imputation**: Age and Embarked filled intelligently
- **Feature Importance Plot**: Understand what drives survival predictions
- **Cross-Validation**: K-Fold validation for reliable performance estimates

---

## 🔧 Tech Stack

| Tool | Purpose |
|---|---|
| Python | Core language |
| Scikit-learn | Random Forest model |
| Pandas, NumPy | Data manipulation |
| Matplotlib / Seaborn | Visualization |
| Jupyter Notebook | Interactive development |

---

## 📦 Project Structure

```
Titanic_ML_Random_Forest/
│
├── notebooks/
│   └── titanic_random_forest.ipynb   # Main analysis & modeling notebook
├── data/
│   ├── train.csv                      # Training data (from Kaggle)
│   └── test.csv                       # Test data (from Kaggle)
├── submissions/
│   └── submission.csv                 # Kaggle submission file
├── requirements.txt
└── README.md
```

---

## 🚀 Getting Started

```bash
# Clone the repository
git clone https://github.com/eboekenh/Titanic_ML_Random_Forest.git
cd Titanic_ML_Random_Forest

# Install dependencies
pip install -r requirements.txt

# Run the notebook
jupyter notebook notebooks/titanic_random_forest.ipynb
```

> **Note**: Download the dataset from [Kaggle](https://www.kaggle.com/c/titanic/data) and place `train.csv` and `test.csv` in the `data/` folder.

---

## 📊 Approach

1. **Exploratory Data Analysis** — Survival rates by class, sex, age, and fare
2. **Feature Engineering** — Extract titles, create FamilySize, fill missing values
3. **Model Training** — Random Forest with hyperparameter tuning
4. **Evaluation** — Accuracy, confusion matrix, classification report
5. **Submission** — Generate predictions for Kaggle leaderboard

---

## 📄 License

This project is licensed under the MIT License.

---

## 👤 Author

**[@eboekenh](https://github.com/eboekenh)**