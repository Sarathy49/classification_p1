# train_model.py

import pandas as pd
import numpy as np
import pickle
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import cross_val_score
from sklearn.metrics import classification_report, accuracy_score, confusion_matrix

# Load dataset
df = pd.read_excel("inventory_cleaned_dataset.xlsx")
y = df['High_Shortfall_Risk']

# Drop leakage columns
X = df.drop(columns=[
    'High_Shortfall_Risk',
    'Shortfall',
    'Shortfall_Percentage',
    'Delivered Quantity',
    'Financial_Loss',
    'Inventory Value',
    'Delivery Delay',
    'Delivery_Lead_Time',
    'Delay Status',
    'Fulfillment Quantity',
    'Total Quantity'
], errors='ignore')
# Encode categorical variables
X = pd.get_dummies(X, drop_first=True)

# Save columns for app
with open("columns.pkl", "wb") as f:
    pickle.dump(X.columns, f)

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# Train model
model = RandomForestClassifier(
    n_estimators=200,
    max_depth=15,
    min_samples_leaf=10,
    class_weight='balanced',
    random_state=42
)

model.fit(X_train, y_train)
y_pred = model.predict(X_test)


print("Accuracy:", accuracy_score(y_test, y_pred))
print("\nClassification Report:\n")
print(classification_report(y_test, y_pred))

print("\nConfusion Matrix:\n")
print(confusion_matrix(y_test, y_pred))



y_prob = model.predict_proba(X_test)[:, 1]

roc_score = roc_auc_score(y_test, y_prob)
print("ROC-AUC Score:", roc_score)

# Perform 5-fold cross validation
cv_scores = cross_val_score(
    model,
    X,
    y,
    cv=5,
    scoring='accuracy'
)

print("Cross-Validation Scores:", cv_scores)
print("Mean CV Accuracy:", np.mean(cv_scores))
print("Std Dev:", np.std(cv_scores))
print(X.columns)
feature_importance = pd.Series(
    model.feature_importances_,
    index=X.columns
).sort_values(ascending=False)

print(feature_importance.head(10))

# Save model
with open("model.pkl", "wb") as f:
    pickle.dump(model, f)

print("Model trained and saved successfully!")