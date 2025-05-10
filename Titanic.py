import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

     

df_train = pd.read_csv("titanic/train.csv")

     

df_train.info()
df_train.describe()
df_train.head()

 

df_train['Age'].fillna(df_train['Age'].median(), inplace=True)

df_train['Embarked'].fillna(df_train['Embarked'].mode()[0], inplace=True)

if 'Cabin' in df_train.columns:
    df_train['Has_Cabin'] = df_train['Cabin'].notnull().astype(int)
    df_train.drop(columns=['Cabin'], inplace=True)  # Drop original column
else:
    print("Cabin column already processed or not present in the DataFrame.")
     


sns.countplot(x='Survived', data=df_train)
plt.title("Survival Count")
plt.show()

     


sns.barplot(x='Sex', y='Survived', data=df_train)
plt.title("Survival Rate by Gender")


sns.barplot(x='Pclass', y='Survived', data=df_train)
plt.title("Survival Rate by Passenger Class")


sns.histplot(df_train['Age'], kde=True, bins=30)
plt.title("Age Distribution of Passengers")


df_train['Family_Size'] = df_train['SibSp'] + df_train['Parch'] + 1

     

df_train['Sex'] = df_train['Sex'].map({'male': 0, 'female': 1})

     

df_test = pd.read_csv("titanic/test.csv")
df_test.info()
df_test.head()

df_test['Age'].fillna(df_test['Age'].median(), inplace=True)


df_test['Fare'].fillna(df_test['Fare'].median(), inplace=True)
df_test['Embarked'].fillna(df_test['Embarked'].mode()[0], inplace=True)

df_test['Has_Cabin'] = df_test['Cabin'].notnull().astype(int)
df_test.drop(columns=['Cabin'], inplace=True)
   

df_test['Sex'] = df_test['Sex'].map({'male': 0, 'female': 1})
df_test = pd.get_dummies(df_test, columns=['Embarked'], drop_first=True)

   
df_test['Family_Size'] = df_test['SibSp'] + df_test['Parch'] + 1

     

df_submission = pd.read_csv("titanic/gender_submission.csv")
df_submission.head()
df_train['Prediction'] = (df_train['Sex'] == 1).astype(int)
accuracy = (df_train['Prediction'] == df_train['Survived']).mean()
print(f"Accuracy of gender-based model: {accuracy:.2%}")



features = ['Pclass', 'Sex', 'Age', 'Fare', 'Family_Size', 'Has_Cabin']
X_train = df_train[features]
y_train = df_train['Survived']

X_test = df_test[features]
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

X_train_split, X_val, y_train_split, y_val = train_test_split(X_train, y_train, test_size=0.2, random_state=42)

model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train_split, y_train_split)

y_pred = model.predict(X_val)
print(f"Validation Accuracy: {accuracy_score(y_val, y_pred):.2%}")
predictions = model.predict(X_test)

submission = pd.DataFrame({'PassengerId': df_test['PassengerId'], 'Survived': predictions})
submission.to_csv('submission.csv', index=False)