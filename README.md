# Titanic Survival Prediction

A reproducible, leakage-free machine learning pipeline predicting passenger survival on the [Kaggle Titanic dataset](https://www.kaggle.com/c/titanic). The workflow covers exploratory data analysis (EDA), domain-driven feature engineering, scikit-learn `ColumnTransformer` preprocessing, baseline comparison via 5-fold Stratified Cross-Validation, hold-out evaluation, and Kaggle submission generation.

## Dataset Description

Three CSV files are stored under `titanic/`:

| File | Rows | Columns | Purpose |
| :--- | ---: | ---: | :--- |
| `titanic/train.csv` | 891 | 12 | Labeled training set (`Survived`: 0 = No, 1 = Yes) |
| `titanic/test.csv` | 418 | 11 | Unlabeled test set for submission predictions |
| `titanic/gender_submission.csv` | 418 | 2 | Reference gender-only baseline submission |

### Missing Values & Target Balance

- **Train missing values:** `Age` (177, 19.9%), `Cabin` (687, 77.1%), `Embarked` (2, 0.2%)
- **Test missing values:** `Age` (86, 20.6%), `Fare` (1, 0.2%), `Cabin` (327, 78.2%)
- **Training target distribution:** 549 Did Not Survive (`61.62%`), 342 Survived (`38.38%`)

## Feature Engineering & Preprocessing Pipeline

Deterministic, stateless feature engineering is applied identically to train and test sets before any cross-validation or splitting:

- **`Has_Cabin`**: Binary flag (`1` if `Cabin` is present, else `0`) capturing cabin availability as a socioeconomic proxy.
- **`Family_Size`**: `SibSp + Parch + 1` (total party size including the passenger).
- **`Is_Alone`**: Binary flag (`1` if `Family_Size == 1`, else `0`).
- **`Title`**: Honorific extracted from `Name` via regex. `Mlle` and `Ms` are normalized to `Miss`, `Mme` to `Mrs`, and infrequent titles (`Dr`, `Rev`, `Col`, `Major`, `Don`, `Dona`, `Lady`, `Sir`, `Capt`, `the Countess`, `Jonkheer`) are grouped as `Rare`.

Training set title counts: `Mr` (517), `Miss` (185), `Mrs` (126), `Master` (40), `Rare` (23).

### Leakage-Free `scikit-learn` Pipeline

All imputation and encoding are fit strictly inside each training fold via `ColumnTransformer` + `Pipeline` (preventing train/test leakage such as test-median imputation):

- **Numeric features** (`Pclass`, `Age`, `Fare`, `Family_Size`, `Has_Cabin`, `Is_Alone`): `SimpleImputer(strategy="median")`
- **Categorical features** (`Sex`, `Embarked`, `Title`): `SimpleImputer(strategy="most_frequent")` → `OneHotEncoder(handle_unknown="ignore")`
- **Classifier:** `RandomForestClassifier(n_estimators=300, max_depth=7, min_samples_leaf=2, random_state=42)`

## Exploratory Data Analysis

![Titanic Survival EDA Overview](outputs/eda_survival_overview.png)

## Model Evaluation & Results

### Baseline & 5-Fold Stratified Cross-Validation

Evaluated with `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)`. The gender-only baseline predicts `Survived = 1` for all female passengers (full training set accuracy: **`78.68%`**).

| Model | CV Accuracy | CV F1 | CV ROC-AUC |
| :--- | :---: | :---: | :---: |
| Gender Baseline (`Sex == "female"`) | `78.68% ± 1.88%` | `0.7094 ± 0.0316` | `0.7667 ± 0.0234`* |
| Original 6-Feature RF (leak-free) | `81.93% ± 2.75%` | `0.7598 ± 0.0385` | `0.8694 ± 0.0223` |
| **Upgraded RF Pipeline** | **`83.28% ± 0.99%`** | **`0.7681 ± 0.0149`** | **`0.8757 ± 0.0201`** |

*\*Gender baseline ROC-AUC is computed on binary predictions.*

![Model Comparison — 5-Fold Stratified CV](outputs/model_comparison.png)

### Hold-Out Validation (80/20 Stratified Split, `random_state=42`)

Split sizes: 712 training rows / 179 validation rows.

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Original 6-Feature RF (leak-free) | `80.45%` | — | — | `0.7407` | `0.8501` |
| **Upgraded RF Pipeline** | **`81.56%`** | **`0.8000`** | **`0.6957`** | **`0.7442`** | **`0.8493`** |

Confusion Matrix (Upgraded RF Pipeline, rows = True, cols = Predicted):

```text
[[98 12]
 [21 48]]
```

![Validation Confusion Matrix](outputs/confusion_matrix.png)

### Top Feature Importances (Full-Data Upgraded RF Pipeline)

Top predictors by Mean Decrease in Impurity (Gini importance): `Title: Mr` (`0.1660`), `Sex: Male` (`0.1455`), `Sex: Female` (`0.1301`), `Fare` (`0.1268`), `Pclass` (`0.0965`), `Age` (`0.0886`), `Family Size` (`0.0705`), `Has Cabin` (`0.0432`), `Title: Miss` (`0.0352`), and `Title: Mrs` (`0.0286`).

![Top 15 Feature Importances](outputs/feature_importance.png)

### Submission Output

The final upgraded pipeline is refit on all 891 training rows to generate `submission.csv`:

- **Shape & schema:** 418 rows, columns `['PassengerId', 'Survived']`, 0 missing values, binary integers `[0, 1]`
- **Predicted counts:** 268 Did Not Survive (`64.1%`), 150 Survived (`35.9%`)
- **Comparison vs `titanic/gender_submission.csv`:** 266 / 152 reference split, **`90.91%`** agreement (380/418 rows)

## Key Findings

1. **Social role and sex dominate survival:** `Title: Mr`, `Sex: Male`, and `Sex: Female` rank as the top three predictors, reflecting evacuation priority ("women and children first").
2. **Socioeconomic status matters strongly:** 1st Class passengers survived at `63.0%` vs `47.3%` (2nd) and `24.2%` (3rd), reinforced by `Fare` (`#4`) and `Has_Cabin` (`#8`).
3. **Regularization + engineered features cut variance sharply:** Adding `Embarked`, `Title`, and `Is_Alone` alongside mild tree regularization (`max_depth=7`, `min_samples_leaf=2`) raised 5-fold CV accuracy from `81.93%` to **`83.28%`** while cutting cross-fold standard deviation nearly in thirds (`±2.75%` → `±0.99%`).
4. **Refined predictions beyond the gender heuristic:** The upgraded model agrees with `gender_submission.csv` on `90.91%` of test rows, adjusting predictions on 38 passengers where class, age, title, fare, or family context overrides the simple gender rule.

## Project Structure

```text
PRODIGY_DS_02/
├── Titanic.py                 # End-to-end EDA, CV, hold-out eval, figures & submission
├── requirements.txt           # Python dependencies
├── submission.csv             # Final test-set predictions (418 rows)
├── outputs/
│   ├── eda_survival_overview.png
│   ├── model_comparison.png
│   ├── confusion_matrix.png
│   └── feature_importance.png
├── titanic/
│   ├── train.csv
│   ├── test.csv
│   └── gender_submission.csv
├── .gitignore
├── LICENSE
└── README.md
```

## Setup & Usage

```bash
pip install -r requirements.txt
python Titanic.py
```

By default, plots are saved headlessly to `outputs/`. Pass `--show` to also display them interactively:

```bash
python Titanic.py --show
```

## Acknowledgments

- [Kaggle Titanic: Machine Learning from Disaster](https://www.kaggle.com/c/titanic)
- Built with `pandas`, `numpy`, `matplotlib`, `seaborn`, and `scikit-learn`

## License

This project is licensed under the MIT License — see [LICENSE](LICENSE) for details.
