# Titanic Survival Prediction

## Project Overview
This project predicts passenger survival on the Titanic using machine learning techniques. It is based on the classic Kaggle Titanic dataset and demonstrates data preprocessing, exploratory data analysis, feature engineering, and model building with a Random Forest classifier.

## Dataset Description
The project uses three main CSV files located in the `titanic/` directory:
- `train.csv`: Training data with features and survival labels (891 rows)
- `test.csv`: Test data for prediction (418 rows)
- `gender_submission.csv`: Example submission file for Kaggle

### Features
- `PassengerId`: Unique identifier for each passenger
- `Survived`: Survival (0 = No, 1 = Yes) [train only]
- `Pclass`: Ticket class (1 = 1st, 2 = 2nd, 3 = 3rd)
- `Name`, `Sex`, `Age`, `SibSp`, `Parch`, `Ticket`, `Fare`, `Cabin`, `Embarked`: Various passenger details

## Project Structure
```
├── Titanic.py           # Main script for data processing, modeling, and prediction
├── README.md            # Project documentation
└── titanic/
    ├── train.csv        # Training dataset
    ├── test.csv         # Test dataset
    └── gender_submission.csv # Sample submission
```

## Setup Instructions
1. **Clone the repository** (if applicable) and navigate to the project directory.
2. **Install dependencies**:
   ```bash
   pip install pandas numpy matplotlib seaborn scikit-learn
   ```
3. **Ensure the data files are in the `titanic/` directory** as shown above.

## Usage
To run the full pipeline and generate predictions:
```bash
python Titanic.py
```
- This will output data info, model accuracy, and create a `submission.csv` file with predictions for the test set.

## Model Details
- **Preprocessing**: Handles missing values, encodes categorical variables, and creates new features (`Family_Size`, `Has_Cabin`).
- **Exploratory Data Analysis**: Visualizes survival rates by gender, class, and age distribution.
- **Model**: Random Forest Classifier (scikit-learn)
- **Validation**: Splits training data for validation and prints accuracy.

## Results
- Gender-based baseline model accuracy: ~78.68%
- Random Forest validation accuracy: ~79.33%
- The final predictions are saved in `submission.csv`.

## Acknowledgments
- [Kaggle Titanic Competition](https://www.kaggle.com/c/titanic)
- scikit-learn, pandas, matplotlib, seaborn

---
Feel free to modify or extend this project for further experimentation or improved models! 