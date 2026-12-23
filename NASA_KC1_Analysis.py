# NASA KC1 Software Defect Prediction
# Student: Tatheer Fatima | Roll Number: 23014198-090 | Group: 13
#
# This script is an exported copy of the code cells in the submitted notebook.
# The notebook is the primary source and preserves the original cell structure,
# outputs, and visualizations.
#
# Install dependencies with:
#     pip install -r requirements.txt
#
# Dataset: OpenML dataset 1067 (kc1), target column: defects.


# ================== Original notebook code cell 1 ==================
# Notebook setup command (run separately): pip install -r requirements.txt


# ================== Original notebook code cell 2 ==================
import openml
import xgboost
import sklearn
import pandas
import numpy
import matplotlib
import seaborn
import shap
import joblib

print("All Libraries Imported Successfully!")

print("XGBoost Version:", xgboost.__version__)
print("Pandas Version:", pandas.__version__)
print("Scikit-learn Version:", sklearn.__version__)


# ================== Original notebook code cell 3 ==================

# Step 5: Environment Configuration

import openml
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import xgboost as xgb
import sklearn

from xgboost import XGBClassifier

from sklearn.model_selection import (
    train_test_split,
    RandomizedSearchCV,
    StratifiedKFold
)

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    matthews_corrcoef,
    confusion_matrix,
    classification_report,
    roc_curve
)

import warnings
warnings.filterwarnings("ignore")

# Set random seed
RANDOM_STATE = 42

# Configure visualization
sns.set_theme(style="whitegrid")

print("Environment Configured Successfully!")
print("Random State:", RANDOM_STATE)
print("XGBoost:", xgb.__version__)
print("Pandas:", pd.__version__)


# ================== Original notebook code cell 4 ==================
dataset = openml.datasets.get_dataset(1067)

print("Dataset Name:", dataset.name)
print("Dataset ID:", dataset.dataset_id)
print("Target Attribute:", dataset.default_target_attribute)


# ================== Original notebook code cell 5 ==================
X, y, categorical_indicator, attribute_names = dataset.get_data(
    target=dataset.default_target_attribute,
    dataset_format="dataframe"
)

print("Dataset Downloaded Successfully!")
print("Features Shape:", X.shape)
print("Target Shape:", y.shape)

print("\nFirst 5 Rows:")
display(X.head())

print("\nTarget Distribution:")
print(y.value_counts(dropna=False))


# ================== Original notebook code cell 6 ==================
print("Missing Values in Each Column:")
print(X.isnull().sum())

print("\nTotal Missing Values:")
print(X.isnull().sum().sum())


# ================== Original notebook code cell 7 ==================
print("Duplicate Rows:", X.duplicated().sum())


# ================== Original notebook code cell 8 ==================
print("Feature Data Types:")
print(X.dtypes)

print("\nDataset Information:")
X.info()


# ================== Original notebook code cell 9 ==================
# Combine features and target
data_check = X.copy()
data_check["defects"] = y.values

# Group identical feature rows and check their labels
duplicate_groups = (
    data_check
    .groupby(list(X.columns))["defects"]
    .agg(["size", "nunique"])
)

# Groups containing duplicate feature rows
duplicate_groups = duplicate_groups[duplicate_groups["size"] > 1]

# Groups where identical features have different labels
conflicting_groups = duplicate_groups[duplicate_groups["nunique"] > 1]

# Groups where identical features have the same label
consistent_groups = duplicate_groups[duplicate_groups["nunique"] == 1]

print("Total Duplicate Feature Groups:", len(duplicate_groups))
print("Groups with Same Labels:", len(consistent_groups))
print("Groups with Conflicting Labels:", len(conflicting_groups))

print("\nRows in Conflicting Groups:",
      conflicting_groups["size"].sum())

print("\nConflicting Groups Preview:")
display(conflicting_groups.head(10))


# ================== Original notebook code cell 10 ==================

# Combine features and target
data_check = X.copy()
data_check["defects"] = y.values

# Find groups having identical features but different labels
conflict_details = (
    data_check.groupby(list(X.columns), dropna=False)["defects"]
    .agg(
        total_records="size",
        different_labels="nunique",
        label_values=lambda s: list(s.unique())
    )
    .reset_index()
)

conflict_groups = conflict_details[
    conflict_details["different_labels"] > 1
]

print("Total Conflicting Groups:", len(conflict_groups))

print("\nConflicting Groups Details:")
display(conflict_groups.to_string(index=False))


# ================== Original notebook code cell 11 ==================

first_conflict = conflict_groups.iloc[0][X.columns].to_dict()

mask = X.eq(pd.Series(first_conflict)).all(axis=1)

print("Original Records for First Conflicting Group:")
display(data_check.loc[mask])

print("\nOriginal Row Indices:")
print(data_check.index[mask].tolist())


# ================== Original notebook code cell 12 ==================

from sklearn.model_selection import StratifiedGroupKFold

print("StratifiedGroupKFold imported successfully!")


# ================== Original notebook code cell 13 ==================

# Assign same group ID to identical feature rows
groups = X.groupby(
    list(X.columns),
    sort=False,
    dropna=False
).ngroup()

print("Total Records:", len(X))
print("Total Unique Feature Groups:", groups.nunique())
print("Total Repeated Records:", groups.duplicated().sum())


# ================== Original notebook code cell 14 ==================

# First split: 70% training and 30% temporary data

split1 = StratifiedGroupKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

train_idx, temp_idx = next(
    split1.split(X, y, groups)
)

# Create temporary dataset
X_temp = X.iloc[temp_idx]
y_temp = y.iloc[temp_idx]
groups_temp = groups.iloc[temp_idx]

# Second split: divide temporary data into validation and test
split2 = StratifiedGroupKFold(
    n_splits=2,
    shuffle=True,
    random_state=42

)

val_relative_idx, test_relative_idx = next(
    split2.split(X_temp, y_temp, groups_temp)
)

# Create final datasets
X_train = X.iloc[train_idx].copy()
y_train = y.iloc[train_idx].copy()

X_val = X_temp.iloc[val_relative_idx].copy()
y_val = y_temp.iloc[val_relative_idx].copy()

X_test = X_temp.iloc[test_relative_idx].copy()
y_test = y_temp.iloc[test_relative_idx].copy()

print("Data Splitting Completed!")
print("--------------------------------")
print("Training Shape:", X_train.shape)
print("Validation Shape:", X_val.shape)
print("Testing Shape:", X_test.shape)


# ================== Original notebook code cell 15 ==================

print("Training Class Distribution:")
print(y_train.value_counts())

print("\nValidation Class Distribution:")
print(y_val.value_counts())

print("\nTesting Class Distribution:")
print(y_test.value_counts())


# ================== Original notebook code cell 16 ==================

train_groups = set(groups.iloc[train_idx])
val_groups = set(groups_temp.iloc[val_relative_idx])
test_groups = set(groups_temp.iloc[test_relative_idx])

print("Train-Validation Overlap:",
      len(train_groups.intersection(val_groups)))

print("Train-Test Overlap:",
      len(train_groups.intersection(test_groups)))

print("Validation-Test Overlap:",
      len(val_groups.intersection(test_groups)))


# ================== Original notebook code cell 17 ==================

print("Training Features:", X_train.shape)
print("Validation Features:", X_val.shape)
print("Testing Features:", X_test.shape)

print("\nTarget Classes:")
print(y_train.unique())

print("\nFeature Columns:")
print(X_train.columns.tolist())


# ================== Original notebook code cell 18 ==================

negative_count = (y_train == False).sum()
positive_count = (y_train == True).sum()

scale_pos_weight = negative_count / positive_count

print("Non-defective Modules:", negative_count)
print("Defective Modules:", positive_count)
print("Scale Positive Weight:", round(scale_pos_weight, 3))


# ================== Original notebook code cell 19 ==================

print("Missing values in training:", X_train.isnull().sum().sum())
print("Missing values in validation:", X_val.isnull().sum().sum())
print("Missing values in testing:", X_test.isnull().sum().sum())

print("\nTraining data ready for XGBoost!")


# ================== Original notebook code cell 20 ==================

from xgboost import XGBClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    matthews_corrcoef,
    confusion_matrix,
    classification_report
)

print("XGBoost and Evaluation Metrics Imported Successfully!")


# ================== Original notebook code cell 21 ==================

baseline_model = XGBClassifier(
    n_estimators=100,
    max_depth=3,
    learning_rate=0.1,
    random_state=42,
    eval_metric="logloss",
    n_jobs=-1
)

print("Baseline XGBoost Model Created!")


# ================== Original notebook code cell 22 ==================

baseline_model.fit(X_train, y_train)

print("Baseline Model Training Completed Successfully!")


# ================== Original notebook code cell 23 ==================
y_val_pred = baseline_model.predict(X_val)

y_val_prob = baseline_model.predict_proba(X_val)[:, 1]

print("Validation Predictions Generated Successfully!")

print("\nFirst 10 Actual Labels:")
print(y_val.iloc[:10].values)

print("\nFirst 10 Predicted Labels:")
print(y_val_pred[:10])


# ================== Original notebook code cell 24 ==================
baseline_accuracy = accuracy_score(y_val, y_val_pred)

baseline_precision = precision_score(
    y_val, y_val_pred, pos_label=True, zero_division=0
)

baseline_recall = recall_score(
    y_val, y_val_pred, pos_label=True, zero_division=0
)

baseline_f1 = f1_score(
    y_val, y_val_pred, pos_label=True, zero_division=0
)

baseline_auc = roc_auc_score(y_val, y_val_prob)

baseline_mcc = matthews_corrcoef(y_val, y_val_pred)

print("BASELINE XGBOOST - VALIDATION RESULTS")
print("--------------------------------------")
print("Accuracy :", round(baseline_accuracy, 4))
print("Precision:", round(baseline_precision, 4))
print("Recall   :", round(baseline_recall, 4))
print("F1 Score :", round(baseline_f1, 4))
print("ROC-AUC  :", round(baseline_auc, 4))
print("MCC      :", round(baseline_mcc, 4))


# ================== Original notebook code cell 25 ==================
print("Classification Report:")
print(classification_report(
    y_val,
    y_val_pred,
    labels=[False, True],
    target_names=["Non-defective", "Defective"],
    zero_division=0
))

print("\nConfusion Matrix:")
print(confusion_matrix(y_val, y_val_pred, labels=[False, True]))


# ================== Original notebook code cell 26 ==================

weighted_model = XGBClassifier(
    n_estimators=100,
    max_depth=3,
    learning_rate=0.1,
    scale_pos_weight=scale_pos_weight,
    random_state=42,
    eval_metric="logloss",
    n_jobs=-1
)

print("Weighted XGBoost Model Created!")
print("Scale Positive Weight:", round(scale_pos_weight, 3))


# ================== Original notebook code cell 27 ==================

weighted_model.fit(X_train, y_train)

print("Weighted Model Training Completed Successfully!")


# ================== Original notebook code cell 28 ==================

y_weighted_pred = weighted_model.predict(X_val)

y_weighted_prob = weighted_model.predict_proba(X_val)[:, 1]

print("Weighted Model Predictions Generated!")


# ================== Original notebook code cell 29 ==================

weighted_accuracy = accuracy_score(y_val, y_weighted_pred)

weighted_precision = precision_score(
    y_val, y_weighted_pred, pos_label=True, zero_division=0
)

weighted_recall = recall_score(
    y_val, y_weighted_pred, pos_label=True, zero_division=0
)

weighted_f1 = f1_score(
    y_val, y_weighted_pred, pos_label=True, zero_division=0
)

weighted_auc = roc_auc_score(y_val, y_weighted_prob)

weighted_mcc = matthews_corrcoef(y_val, y_weighted_pred)

print("WEIGHTED XGBOOST - VALIDATION RESULTS")
print("--------------------------------------")
print("Accuracy :", round(weighted_accuracy, 4))
print("Precision:", round(weighted_precision, 4))
print("Recall   :", round(weighted_recall, 4))
print("F1 Score :", round(weighted_f1, 4))
print("ROC-AUC  :", round(weighted_auc, 4))
print("MCC      :", round(weighted_mcc, 4))

print("\nConfusion Matrix:")
print(confusion_matrix(y_val, y_weighted_pred, labels=[False, True]))


# ================== Original notebook code cell 30 ==================

comparison = pd.DataFrame({
    "Metric": ["Accuracy", "Precision", "Recall", "F1 Score", "ROC-AUC", "MCC"],
    "Baseline": [
        baseline_accuracy,
        baseline_precision,
        baseline_recall,
        baseline_f1,
        baseline_auc,
        baseline_mcc
    ],
    "Weighted": [
        weighted_accuracy,
        weighted_precision,
        weighted_recall,
        weighted_f1,
        weighted_auc,
        weighted_mcc
    ]
})

display(comparison.round(4))


# ================== Original notebook code cell 31 ==================

from sklearn.metrics import roc_curve, auc
import matplotlib.pyplot as plt

# Baseline ROC
fpr_base, tpr_base, _ = roc_curve(y_val, y_val_prob)
auc_base = auc(fpr_base, tpr_base)

# Weighted ROC
fpr_weighted, tpr_weighted, _ = roc_curve(
    y_val, y_weighted_prob
)
auc_weighted = auc(fpr_weighted, tpr_weighted)

# Plot both curves
plt.figure(figsize=(8, 6))

plt.plot(
    fpr_base, tpr_base,
    label=f"Baseline XGBoost (AUC = {auc_base:.4f})"
)

plt.plot(
    fpr_weighted, tpr_weighted,
    label=f"Weighted XGBoost (AUC = {auc_weighted:.4f})"
)

plt.plot([0, 1], [0, 1], linestyle="--", label="Random Classifier")

plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curve: Baseline vs Weighted XGBoost")
plt.legend()
plt.grid(True)
plt.show()


# ================== Original notebook code cell 32 ==================

from sklearn.metrics import roc_curve, auc
import matplotlib.pyplot as plt

# Baseline ROC
fpr_base, tpr_base, _ = roc_curve(y_val, y_val_prob)
auc_base = auc(fpr_base, tpr_base)

# Weighted ROC
fpr_weighted, tpr_weighted, _ = roc_curve(y_val, y_weighted_prob)
auc_weighted = auc(fpr_weighted, tpr_weighted)

# Plot
plt.figure(figsize=(8, 6))

plt.plot(fpr_base, tpr_base,
         label=f"Baseline XGBoost (AUC = {auc_base:.4f})")

plt.plot(fpr_weighted, tpr_weighted,
         label=f"Weighted XGBoost (AUC = {auc_weighted:.4f})")

plt.plot([0, 1], [0, 1], "--", label="Random Classifier")

plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curve: Baseline vs Weighted XGBoost")
plt.legend()
plt.grid(True)
plt.show()


# ================== Original notebook code cell 33 ==================

# Final Evaluation on Unseen Test Dataset

from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, roc_auc_score, confusion_matrix,
    classification_report
)

# Baseline Model Testing
baseline_test_pred = baseline_model.predict(X_test)
baseline_test_prob = baseline_model.predict_proba(X_test)[:, 1]

# Weighted Model Testing
weighted_test_pred = weighted_model.predict(X_test)
weighted_test_prob = weighted_model.predict_proba(X_test)[:, 1]

# Display Results
for name, pred, prob in [
    ("Baseline XGBoost", baseline_test_pred, baseline_test_prob),
    ("Weighted XGBoost", weighted_test_pred, weighted_test_prob)
]:
    print("\n", name, "- FINAL TEST RESULTS")
    print("----------------------------------")
    print("Accuracy :", round(accuracy_score(y_test, pred), 4))
    print("Precision:", round(precision_score(y_test, pred, zero_division=0), 4))
    print("Recall   :", round(recall_score(y_test, pred, zero_division=0), 4))
    print("F1 Score :", round(f1_score(y_test, pred, zero_division=0), 4))
    print("ROC-AUC  :", round(roc_auc_score(y_test, prob), 4))
    print("Confusion Matrix:")
    print(confusion_matrix(y_test, pred, labels=[False, True]))
    print(classification_report(
        y_test, pred,
        labels=[False, True],
        target_names=["Non-defective", "Defective"],
        zero_division=0
    ))


# ================== Original notebook code cell 34 ==================

from xgboost import XGBClassifier
from sklearn.metrics import f1_score, recall_score, precision_score, accuracy_score
import pandas as pd

# Different parameter combinations
parameter_sets = [
    {"n_estimators": 100, "max_depth": 3, "learning_rate": 0.05},
    {"n_estimators": 200, "max_depth": 3, "learning_rate": 0.05},
    {"n_estimators": 100, "max_depth": 4, "learning_rate": 0.05},
    {"n_estimators": 200, "max_depth": 4, "learning_rate": 0.1},
    {"n_estimators": 300, "max_depth": 3, "learning_rate": 0.1}
]

results = []

for params in parameter_sets:
    model = XGBClassifier(
        **params,
        objective="binary:logistic",
        eval_metric="logloss",
        scale_pos_weight=scale_pos_weight,
        random_state=42,
        n_jobs=-1
    )

    model.fit(X_train, y_train)
    predictions = model.predict(X_val)

    results.append({
        **params,
        "Accuracy": accuracy_score(y_val, predictions),
        "Precision": precision_score(y_val, predictions, zero_division=0),
        "Recall": recall_score(y_val, predictions, zero_division=0),
        "F1 Score": f1_score(y_val, predictions, zero_division=0)
    })

tuning_results = pd.DataFrame(results)
tuning_results = tuning_results.sort_values(
    by="F1 Score", ascending=False
)

print("HYPERPARAMETER TUNING RESULTS")
display(tuning_results)


# ================== Original notebook code cell 35 ==================

from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score
)
import pandas as pd

# Same parameters for a fair comparison
common_params = {
    "n_estimators": 100,
    "max_depth": 3,
    "learning_rate": 0.05,
    "objective": "binary:logistic",
    "eval_metric": "logloss",
    "random_state": 42,
    "n_jobs": -1
}

# Model without class weighting
normal_model = XGBClassifier(**common_params)
normal_model.fit(X_train, y_train)

# Model with class weighting
weighted_tuned_model = XGBClassifier(
    **common_params,
    scale_pos_weight=scale_pos_weight
)
weighted_tuned_model.fit(X_train, y_train)

# Validation predictions
normal_pred = normal_model.predict(X_val)
weighted_pred = weighted_tuned_model.predict(X_val)

# Comparison
ablation_results = pd.DataFrame([
    {
        "Model": "Without Class Weighting",
        "Accuracy": accuracy_score(y_val, normal_pred),
        "Precision": precision_score(y_val, normal_pred, zero_division=0),
        "Recall": recall_score(y_val, normal_pred, zero_division=0),
        "F1 Score": f1_score(y_val, normal_pred, zero_division=0)
    },
    {
        "Model": "With Class Weighting",
        "Accuracy": accuracy_score(y_val, weighted_pred),
        "Precision": precision_score(y_val, weighted_pred, zero_division=0),
        "Recall": recall_score(y_val, weighted_pred, zero_division=0),
        "F1 Score": f1_score(y_val, weighted_pred, zero_division=0)
    }
])

display(ablation_results)


# ================== Original notebook code cell 36 ==================

import pandas as pd
import matplotlib.pyplot as plt

# Get feature importance from tuned weighted model
importance = pd.DataFrame({
    "Feature": X_train.columns,
    "Importance": weighted_tuned_model.feature_importances_
})

# Sort features by importance
importance = importance.sort_values(
    by="Importance", ascending=False
)

# Display top 15 features
print("TOP 15 IMPORTANT FEATURES")
display(importance.head(15))

# Plot feature importance
plt.figure(figsize=(10, 7))
top_features = importance.head(15).sort_values(
    by="Importance"
)

plt.barh(
    top_features["Feature"],
    top_features["Importance"]
)

plt.xlabel("Feature Importance")
plt.ylabel("Software Metrics")
plt.title("Top 15 Feature Importance - Weighted XGBoost")
plt.tight_layout()
plt.show()


# ================== Original notebook code cell 37 ==================

import shap
import matplotlib.pyplot as plt

# Create SHAP Tree Explainer
explainer = shap.TreeExplainer(weighted_tuned_model)

# Calculate SHAP values using validation data
shap_values = explainer(X_val)

# SHAP summary plot
plt.figure()
shap.summary_plot(
    shap_values,
    X_val,
    max_display=15,
    show=False
)
plt.title("SHAP Summary Plot - Weighted XGBoost")
plt.tight_layout()
plt.show()

# SHAP feature importance
shap.plots.bar(shap_values, max_display=15)


# ================== Original notebook code cell 38 ==================

import pandas as pd
import numpy as np
from sklearn.metrics import confusion_matrix, classification_report

# Predictions on validation dataset
error_predictions = weighted_tuned_model.predict(X_val)

# Create error analysis table
error_df = X_val.copy()

error_df["Actual"] = np.asarray(y_val)
error_df["Predicted"] = error_predictions

# Identify incorrect predictions
error_df["Error_Type"] = np.where(
    error_df["Actual"] == error_df["Predicted"],
    "Correct",
    np.where(
        error_df["Actual"] == True,
        "False Negative",
        "False Positive"
    )
)

# Display error counts
print("ERROR ANALYSIS SUMMARY")
print(error_df["Error_Type"].value_counts())

# Confusion Matrix
print("\nCONFUSION MATRIX")
print(confusion_matrix(y_val, error_predictions))

# False Negatives
print("\nFALSE NEGATIVES (Missed Defects)")
display(
    error_df[error_df["Error_Type"] == "False Negative"].head(10)
)

# False Positives
print("\nFALSE POSITIVES (Incorrect Defect Alerts)")
display(
    error_df[error_df["Error_Type"] == "False Positive"].head(10)
)


# ================== Original notebook code cell 40 ==================

from xgboost import XGBClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, roc_auc_score, confusion_matrix
)
import pandas as pd

# Combine training and validation data
X_train_final = pd.concat([X_train, X_val])
y_train_final = pd.concat([y_train, y_val])

# Recalculate class weight for combined training data
negative_count = (y_train_final == False).sum()
positive_count = (y_train_final == True).sum()
final_scale_weight = negative_count / positive_count

# Same training data and same test data for all models
models = {
    "Baseline": XGBClassifier(
        n_estimators=100,
        max_depth=3,
        learning_rate=0.1,
        random_state=42,
        eval_metric="logloss",
        n_jobs=-1
    ),

    "Weighted": XGBClassifier(
        n_estimators=100,
        max_depth=3,
        learning_rate=0.1,
        scale_pos_weight=final_scale_weight,
        random_state=42,
        eval_metric="logloss",
        n_jobs=-1
    ),

    "Tuned Weighted": XGBClassifier(
        n_estimators=100,
        max_depth=3,
        learning_rate=0.05,
        scale_pos_weight=final_scale_weight,
        random_state=42,
        eval_metric="logloss",
        n_jobs=-1
    )
}

final_results = []

for name, model in models.items():

    model.fit(X_train_final, y_train_final)

    pred = model.predict(X_test)
    prob = model.predict_proba(X_test)[:, 1]

    final_results.append({
        "Model": name,
        "Accuracy": accuracy_score(y_test, pred),
        "Precision": precision_score(y_test, pred, zero_division=0),
        "Recall": recall_score(y_test, pred, zero_division=0),
        "F1 Score": f1_score(y_test, pred, zero_division=0),
        "ROC-AUC": roc_auc_score(y_test, prob)
    })

    print("\n", name)
    print("Confusion Matrix:")
    print(confusion_matrix(y_test, pred))

final_comparison = pd.DataFrame(final_results)

print("\nFAIR FINAL MODEL COMPARISON")
display(final_comparison.round(4))


# ================== Original notebook code cell 42 ==================

import pandas as pd
import matplotlib.pyplot as plt

final_comparison = pd.DataFrame({
    "Model": ["Baseline", "Weighted", "Tuned Weighted"],
    "Accuracy": [0.8977, 0.7500, 0.7348],
    "Precision": [0.6000, 0.2597, 0.2588],
    "Recall": [0.2069, 0.6897, 0.7586],
    "F1 Score": [0.3077, 0.3774, 0.3860],
    "ROC-AUC": [0.8492, 0.8270, 0.8518]
})

final_comparison.set_index("Model").plot(
    kind="bar",
    figsize=(12, 6)
)

plt.title("Fair Final Comparison of XGBoost Models")
plt.ylabel("Performance Score")
plt.xlabel("Model")
plt.ylim(0, 1)
plt.xticks(rotation=0)
plt.legend(loc="best")
plt.tight_layout()
plt.show()


# ================== Original notebook code cell 46 ==================
# Separate model for convergence analysis

convergence_model = XGBClassifier(
    n_estimators=100,
    max_depth=3,
    learning_rate=0.1,
    random_state=42,
    eval_metric="logloss",
    n_jobs=-1
)

# Train model and record training/validation loss
convergence_model.fit(
    X_train,
    y_train,
    eval_set=[
        (X_train, y_train),
        (X_val, y_val)
    ],
    verbose=False
)

# Get training history
results = convergence_model.evals_result()

# Plot convergence graph
import matplotlib.pyplot as plt

plt.figure(figsize=(9, 5))

plt.plot(
    results["validation_0"]["logloss"],
    label="Training Loss"
)

plt.plot(
    results["validation_1"]["logloss"],
    label="Validation Loss"
)

plt.xlabel("Number of Boosting Rounds")
plt.ylabel("Log Loss")
plt.title("XGBoost Training and Validation Convergence")
plt.legend()
plt.grid(True)
plt.show()


# ================== Original notebook code cell 47 ==================
from xgboost import XGBClassifier
import matplotlib.pyplot as plt

print("XGBoost imported successfully!")


# ================== Original notebook code cell 48 ==================
convergence_model = XGBClassifier(
    n_estimators=100,
    max_depth=3,
    learning_rate=0.1,
    random_state=42,
    eval_metric="logloss",
    n_jobs=-1
)

convergence_model.fit(
    X_train,
    y_train,
    eval_set=[
        (X_train, y_train),
        (X_val, y_val)
    ],
    verbose=False
)

results = convergence_model.evals_result()

plt.figure(figsize=(9, 5))

plt.plot(results["validation_0"]["logloss"], label="Training Loss")
plt.plot(results["validation_1"]["logloss"], label="Validation Loss")

plt.xlabel("Number of Boosting Rounds")
plt.ylabel("Log Loss")
plt.title("XGBoost Training and Validation Convergence")
plt.legend()
plt.grid(True)
plt.show()


# ================== Original notebook code cell 49 ==================
convergence_model = XGBClassifier(
    n_estimators=100,
    max_depth=3,
    learning_rate=0.1,
    random_state=42,
    eval_metric="logloss",
    n_jobs=-1
)

convergence_model.fit(
    X_train,
    y_train,
    eval_set=[
        (X_train, y_train),
        (X_val, y_val)
    ],
    verbose=False
)

results = convergence_model.evals_result()

plt.figure(figsize=(9, 5))
plt.plot(results["validation_0"]["logloss"], label="Training Loss")
plt.plot(results["validation_1"]["logloss"], label="Validation Loss")

plt.xlabel("Boosting Rounds")
plt.ylabel("Log Loss")
plt.title("XGBoost Training and Validation Convergence")
plt.legend()
plt.grid(True)
plt.show()


# ================== Original notebook code cell 50 ==================
plt.figure(figsize=(9, 5))

plt.plot(results["validation_0"]["logloss"], label="Training Loss")
plt.plot(results["validation_1"]["logloss"], label="Validation Loss")

plt.xlabel("Boosting Rounds")
plt.ylabel("Log Loss")
plt.title("XGBoost Training and Validation Convergence")
plt.legend()
plt.grid(True)

plt.savefig(
    "XGBoost_Convergence_Graph.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()

print("Convergence Graph Saved Successfully!")


# ================== Original notebook code cell 51 ==================
from sklearn.metrics import roc_curve, roc_auc_score
import matplotlib.pyplot as plt

plt.figure(figsize=(9, 6))

for name, model in models.items():

    y_probability = model.predict_proba(X_test)[:, 1]

    fpr, tpr, thresholds = roc_curve(
        y_test,
        y_probability
    )

    auc_score = roc_auc_score(y_test, y_probability)

    plt.plot(
        fpr,
        tpr,
        label=f"{name} (AUC = {auc_score:.4f})"
    )

plt.plot([0, 1], [0, 1], linestyle="--", label="Random Classifier")

plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curve - Final XGBoost Model Comparison")

plt.legend()
plt.grid(True)

plt.savefig(
    "NASA_KC1_ROC_Curve.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()

print("ROC Curve Saved Successfully!")


# ================== Original notebook code cell 52 ==================
from sklearn.metrics import precision_recall_curve, average_precision_score
import matplotlib.pyplot as plt

plt.figure(figsize=(9, 6))

for name, model in models.items():

    y_probability = model.predict_proba(X_test)[:, 1]

    precision, recall, thresholds = precision_recall_curve(
        y_test,
        y_probability
    )

    ap_score = average_precision_score(
        y_test,
        y_probability
    )

    plt.plot(
        recall,
        precision,
        label=f"{name} (AP = {ap_score:.4f})"
    )

plt.xlabel("Recall")
plt.ylabel("Precision")
plt.title("Precision-Recall Curve - Final XGBoost Models")
plt.legend()
plt.grid(True)

plt.savefig(
    "NASA_KC1_PR_Curve.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()

print("PR Curve Saved Successfully!")


# ================== Original notebook code cell 53 ==================
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix

fig, axes = plt.subplots(1, 3, figsize=(16, 5))

for ax, (name, model) in zip(axes, models.items()):

    predictions = model.predict(X_test)

    cm = confusion_matrix(y_test, predictions)

    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=["Non-Defective", "Defective"],
        yticklabels=["Non-Defective", "Defective"],
        ax=ax
    )

    ax.set_title(name)
    ax.set_xlabel("Predicted Label")
    ax.set_ylabel("Actual Label")

plt.suptitle("Confusion Matrix - Final XGBoost Models")
plt.tight_layout()

plt.savefig(
    "NASA_KC1_Confusion_Matrix.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()

print("Confusion Matrix Heatmap Saved Successfully!")


# ================== Original notebook code cell 54 ==================
import shap
import matplotlib.pyplot as plt

explainer = shap.TreeExplainer(weighted_tuned_model)
shap_values = explainer(X_val)

# SHAP Summary Plot
plt.figure()
shap.summary_plot(
    shap_values,
    X_val,
    max_display=15,
    show=False
)

plt.title("SHAP Summary Plot - Weighted XGBoost")
plt.tight_layout()

plt.savefig(
    "NASA_KC1_SHAP_Summary.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()

# SHAP Feature Importance Plot
shap.plots.bar(
    shap_values,
    max_display=15,
    show=False
)

plt.savefig(
    "NASA_KC1_SHAP_Feature_Importance.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()

print("Both SHAP Graphs Saved Successfully!")


# ================== Original notebook code cell 55 ==================
import sys
import pandas as pd
import xgboost
import sklearn
import numpy
import matplotlib
import seaborn
import shap
import openml

environment_info = {
    "Python": sys.version,
    "Pandas": pd.__version__,
    "XGBoost": xgboost.__version__,
    "Scikit-learn": sklearn.__version__,
    "NumPy": numpy.__version__,
    "Matplotlib": matplotlib.__version__,
    "Seaborn": seaborn.__version__,
    "SHAP": shap.__version__,
    "OpenML": openml.__version__
}

environment_df = pd.DataFrame(
    list(environment_info.items()),
    columns=["Library", "Version"]
)

display(environment_df)

environment_df.to_csv(
    "NASA_KC1_Environment_Versions.csv",
    index=False
)

print("Environment Versions Saved Successfully!")


# ================== Original notebook code cell 56 ==================
final_comparison.to_csv(
    "NASA_KC1_Final_Model_Comparison.csv",
    index=False
)

print("Final Model Results CSV Saved Successfully!")


# ================== Original notebook code cell 57 ==================
training_logs = results["validation_0"]["logloss"]

validation_logs = results["validation_1"]["logloss"]

logs_df = pd.DataFrame({
    "Boosting_Round": range(1, len(training_logs) + 1),
    "Training_LogLoss": training_logs,
    "Validation_LogLoss": validation_logs
})

display(logs_df.head())

logs_df.to_csv(
    "NASA_KC1_Training_Logs.csv",
    index=False
)

print("Training Logs Saved Successfully!")


# ================== Original notebook code cell 58 ==================

import os
import zipfile

files_to_zip = [
    "XGBoost_Convergence_Graph.png",
    "NASA_KC1_ROC_Curve.png",
    "NASA_KC1_PR_Curve.png",
    "NASA_KC1_Confusion_Matrix.png",
    "NASA_KC1_SHAP_Summary.png",
    "NASA_KC1_SHAP_Feature_Importance.png",
    "NASA_KC1_Environment_Versions.csv",
    "NASA_KC1_Final_Model_Comparison.csv",
    "NASA_KC1_Training_Logs.csv"
]

zip_name = "NASA_KC1_Project_Results.zip"

saved_files = []
missing_files = []

for file in files_to_zip:
    if os.path.exists(file):
        saved_files.append(file)
    else:
        missing_files.append(file)

with zipfile.ZipFile(zip_name, "w") as zipf:
    for file in saved_files:
        zipf.write(file)

print("ZIP file created successfully!")
print("Files included:", len(saved_files))
print("Missing files:", missing_files)
print("ZIP name:", zip_name)


# ================== Original notebook code cell 66 ==================
from IPython.display import Image, display

display(Image(filename="XGBoost_Convergence_Graph.png"))
