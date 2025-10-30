
"""Train script for Customer Churn Prediction.

Usage:
    python train.py

Produces:
  - saved_models/logistic_model.pkl
  - saved_models/gbm_model.pkl  (uses xgboost if installed else sklearn.GradientBoosting)
  - training_report.txt
"""
import pandas as pd
import numpy as np
from pathlib import Path
import pickle
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import classification_report, accuracy_score
try:
    import xgboost as xgb
    XGBOOST_AVAILABLE = True
except Exception:
    XGBOOST_AVAILABLE = False

root = Path(__file__).resolve().parent
df = pd.read_csv(root / 'data' / 'sample_churn.csv')
X = df.drop(columns=['churn'])
# simple encoding for categorical columns
X = pd.get_dummies(X, drop_first=True)
y = df['churn']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

# Logistic Regression
lr = LogisticRegression(max_iter=1000)
lr.fit(X_train, y_train)
y_pred = lr.predict(X_test)
with open(root / 'saved_models' / 'logistic_model.pkl', 'wb') as f:
    pickle.dump(lr, f)

report = []
report.append('Logistic Regression:\n')
report.append('Accuracy: {:.4f}\n'.format(accuracy_score(y_test, y_pred)))
report.append(classification_report(y_test, y_pred))

# Gradient / XGBoost
if XGBOOST_AVAILABLE:
    model = xgb.XGBClassifier(use_label_encoder=False, eval_metric='logloss', verbosity=0)
else:
    model = GradientBoostingClassifier()
model.fit(X_train, y_train)
y_pred2 = model.predict(X_test)
with open(root / 'saved_models' / 'gbm_model.pkl', 'wb') as f:
    pickle.dump(model, f)

report.append('\nGBM/XGBoost:\n')
report.append('Accuracy: {:.4f}\n'.format(accuracy_score(y_test, y_pred2)))
report.append(classification_report(y_test, y_pred2))

with open(root / 'training_report.txt', 'w') as f:
    f.write('\n'.join(report))

print('Training complete. Models saved to saved_models/. Report saved to training_report.txt')
