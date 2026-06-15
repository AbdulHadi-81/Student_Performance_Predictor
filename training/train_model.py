import pandas as pd
import os

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from sklearn.metrics import mean_absolute_error, accuracy_score
import pickle

file_path = os.path.join(os.path.dirname(__file__), "..", "data", "student_data.csv")
df = pd.read_csv(file_path)

print("Dataset Loaded Successfully")
print(df.head())


categorical_cols = df.select_dtypes(include="object").columns
numeric_cols = df.select_dtypes(exclude="object").columns

for col in categorical_cols:
    df[col].fillna(df[col].mode()[0], inplace=True)

for col in numeric_cols:
    df[col].fillna(df[col].median(), inplace=True)


le = LabelEncoder()

for col in df.columns:
    if df[col].dtype == "object":
        df[col] = le.fit_transform(df[col])


print("Columns in dataset:", df.columns)


# IMPORTANT: change if your dataset uses different name
target_col = "G3"

if target_col not in df.columns:
    raise Exception("Target column G3 not found. Check dataset!")

# Regression target
y_reg = df[target_col]




def categorize(score):
    if score < 10:
        return 0   
    elif score < 15:
        return 1   
    else:
        return 2   

df["performance"] = df[target_col].apply(categorize)
y_clf = df["performance"]


features = [
    "studytime",
    "failures",
    "absences",
    "G1",
    "G2",
    "Medu",
    "Fedu",
    "goout",
    "health",
    "Dalc",
    "Walc"
]

X = df[features]

categorical_cols = X.select_dtypes(include="object").columns

from sklearn.preprocessing import LabelEncoder

for col in categorical_cols:
    le = LabelEncoder()
    X[col] = le.fit_transform(X[col])


X_train, X_test, y_train_reg, y_test_reg = train_test_split(
    X, y_reg, test_size=0.2, random_state=42
)

X_train_c, X_test_c, y_train_clf, y_test_clf = train_test_split(
    X, y_clf, test_size=0.2, random_state=42
)


reg_model = RandomForestRegressor(n_estimators=100, random_state=42)
reg_model.fit(X_train, y_train_reg)

y_pred_reg = reg_model.predict(X_test)

mae = mean_absolute_error(y_test_reg, y_pred_reg)
print("\nRegression MAE:", mae)


clf_model = RandomForestClassifier(n_estimators=100, random_state=42)
clf_model.fit(X_train_c, y_train_clf)

y_pred_clf = clf_model.predict(X_test_c)

acc = accuracy_score(y_test_clf, y_pred_clf)
print("Classification Accuracy:", acc)

import os

base_dir = os.path.dirname(os.path.dirname(__file__))
model_dir = os.path.join(base_dir, "model")

os.makedirs(model_dir, exist_ok=True)

pickle.dump(reg_model, open(os.path.join(model_dir, "regression_model.pkl"), "wb"))
pickle.dump(clf_model, open(os.path.join(model_dir, "classification_model.pkl"), "wb"))
pickle.dump(features, open(os.path.join(model_dir, "features.pkl"), "wb"))

print("\nModels saved successfully!")
