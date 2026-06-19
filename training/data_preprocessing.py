import json
import os
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from pandas.api.types import is_numeric_dtype, is_object_dtype, is_string_dtype
from sklearn.model_selection import train_test_split


BASE_DIR = Path(__file__).resolve().parent.parent
RAW_DATA_PATH = BASE_DIR / "data" / "student_data.csv"
PROCESSED_DIR = BASE_DIR / "data" / "processed"
VISUALIZATION_DIR = BASE_DIR / "static" / "visualizations"

TARGET_COLUMN = "G3"
TEST_SIZE = 0.2
RANDOM_STATE = 42

# Feature selection: these columns are strongly related to student performance
# and are already available in the current dataset.
SELECTED_FEATURES = [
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
    "Walc",
]


def create_output_folders():
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    VISUALIZATION_DIR.mkdir(parents=True, exist_ok=True)


def load_dataset():
    if not RAW_DATA_PATH.exists():
        raise FileNotFoundError(f"Dataset not found: {RAW_DATA_PATH}")

    df = pd.read_csv(RAW_DATA_PATH)
    print("Dataset loaded successfully")
    print(f"Rows: {df.shape[0]}, Columns: {df.shape[1]}")
    return df


def clean_data(df):
    df = df.copy()

    # Remove leading/trailing spaces from column names and text values.
    df.columns = df.columns.str.strip()
    text_columns = [
        column
        for column in df.columns
        if is_object_dtype(df[column]) or is_string_dtype(df[column])
    ]
    for column in text_columns:
        df[column] = df[column].astype(str).str.strip()
        df[column] = df[column].replace({"": pd.NA, "nan": pd.NA, "None": pd.NA})

    before_duplicates = len(df)
    df = df.drop_duplicates()
    removed_duplicates = before_duplicates - len(df)

    return df, removed_duplicates


def handle_missing_values(df):
    df = df.copy()
    missing_before = df.isnull().sum()

    numeric_columns = [column for column in df.columns if is_numeric_dtype(df[column])]
    categorical_columns = [
        column
        for column in df.columns
        if is_object_dtype(df[column]) or is_string_dtype(df[column])
    ]

    for column in numeric_columns:
        df[column] = df[column].fillna(df[column].median())

    for column in categorical_columns:
        mode_value = df[column].mode(dropna=True)
        fill_value = mode_value.iloc[0] if not mode_value.empty else "Unknown"
        df[column] = df[column].fillna(fill_value)

    missing_after = df.isnull().sum()
    return df, missing_before, missing_after


def select_features(df):
    missing_columns = [
        column for column in SELECTED_FEATURES + [TARGET_COLUMN] if column not in df.columns
    ]

    if missing_columns:
        raise ValueError(f"Required columns missing from dataset: {missing_columns}")

    selected_df = df[SELECTED_FEATURES + [TARGET_COLUMN]].copy()
    return selected_df


def save_visualizations(df):
    sns.set_theme(style="whitegrid")

    plt.figure(figsize=(8, 5))
    sns.histplot(df[TARGET_COLUMN], bins=15, kde=True, color="#246BFE")
    plt.title("Final Grade Distribution")
    plt.xlabel("Final Grade (G3)")
    plt.ylabel("Number of Students")
    plt.tight_layout()
    plt.savefig(VISUALIZATION_DIR / "final_grade_distribution.png", dpi=160)
    plt.close()

    plt.figure(figsize=(10, 7))
    correlation = df.corr(numeric_only=True)
    sns.heatmap(correlation, annot=True, cmap="coolwarm", fmt=".2f", linewidths=0.5)
    plt.title("Feature Correlation Heatmap")
    plt.tight_layout()
    plt.savefig(VISUALIZATION_DIR / "correlation_heatmap.png", dpi=160)
    plt.close()

    feature_correlation = (
        correlation[TARGET_COLUMN]
        .drop(TARGET_COLUMN)
        .sort_values(key=lambda values: values.abs(), ascending=False)
    )

    plt.figure(figsize=(9, 5))
    sns.barplot(
        x=feature_correlation.values,
        y=feature_correlation.index,
        hue=feature_correlation.index,
        palette="viridis",
        legend=False,
    )
    plt.title("Selected Feature Correlation With Final Grade")
    plt.xlabel("Correlation With G3")
    plt.ylabel("Feature")
    plt.tight_layout()
    plt.savefig(VISUALIZATION_DIR / "feature_target_correlation.png", dpi=160)
    plt.close()

    plt.figure(figsize=(7, 5))
    sns.scatterplot(data=df, x="G2", y=TARGET_COLUMN, color="#0E7C66")
    plt.title("Previous Grade G2 vs Final Grade G3")
    plt.xlabel("Second Period Grade (G2)")
    plt.ylabel("Final Grade (G3)")
    plt.tight_layout()
    plt.savefig(VISUALIZATION_DIR / "g2_vs_final_grade.png", dpi=160)
    plt.close()


def encode_features(df):
    X = df.drop(columns=[TARGET_COLUMN])
    y = df[TARGET_COLUMN]

    X_encoded = pd.get_dummies(X, drop_first=True)
    processed_df = pd.concat([X_encoded, y], axis=1)

    return X_encoded, y, processed_df


def split_and_save_data(X, y, processed_df):
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
    )

    processed_df.to_csv(PROCESSED_DIR / "processed_student_data.csv", index=False)
    X_train.to_csv(PROCESSED_DIR / "X_train.csv", index=False)
    X_test.to_csv(PROCESSED_DIR / "X_test.csv", index=False)
    y_train.to_csv(PROCESSED_DIR / "y_train.csv", index=False)
    y_test.to_csv(PROCESSED_DIR / "y_test.csv", index=False)

    metadata = {
        "target_column": TARGET_COLUMN,
        "selected_features": list(X.columns),
        "test_size": TEST_SIZE,
        "random_state": RANDOM_STATE,
        "train_rows": int(X_train.shape[0]),
        "test_rows": int(X_test.shape[0]),
    }

    with open(PROCESSED_DIR / "preprocessing_metadata.json", "w", encoding="utf-8") as file:
        json.dump(metadata, file, indent=4)

    return X_train, X_test, y_train, y_test


def save_summary(original_df, cleaned_df, removed_duplicates, missing_before, missing_after):
    summary_path = PROCESSED_DIR / "preprocessing_summary.txt"

    with open(summary_path, "w", encoding="utf-8") as file:
        file.write("Student Performance Dataset Preprocessing Summary\n")
        file.write("=================================================\n\n")
        file.write(f"Original shape: {original_df.shape[0]} rows, {original_df.shape[1]} columns\n")
        file.write(f"After cleaning: {cleaned_df.shape[0]} rows, {cleaned_df.shape[1]} columns\n")
        file.write(f"Duplicate rows removed: {removed_duplicates}\n\n")

        file.write("Missing values before handling:\n")
        file.write(missing_before.to_string())
        file.write("\n\nMissing values after handling:\n")
        file.write(missing_after.to_string())
        file.write("\n\nSelected features:\n")
        for feature in SELECTED_FEATURES:
            file.write(f"- {feature}\n")
        file.write(f"\nTarget column: {TARGET_COLUMN}\n")


def main():
    create_output_folders()

    original_df = load_dataset()
    cleaned_df, removed_duplicates = clean_data(original_df)
    filled_df, missing_before, missing_after = handle_missing_values(cleaned_df)
    selected_df = select_features(filled_df)

    save_visualizations(selected_df)

    X_encoded, y, processed_df = encode_features(selected_df)
    X_train, X_test, y_train, y_test = split_and_save_data(X_encoded, y, processed_df)

    save_summary(original_df, selected_df, removed_duplicates, missing_before, missing_after)

    print("\nData preprocessing completed successfully")
    print(f"Processed data saved in: {PROCESSED_DIR}")
    print(f"Visualizations saved in: {VISUALIZATION_DIR}")
    print(f"Training rows: {X_train.shape[0]}")
    print(f"Testing rows: {X_test.shape[0]}")
    print(f"Features used: {list(X_encoded.columns)}")


if __name__ == "__main__":
    main()
