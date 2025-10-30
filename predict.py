
"""Example prediction script.
Loads saved_models/logistic_model.pkl and runs inference on a small sample.
Usage:
  python predict.py
"""
import pandas as pd
import pickle
from pathlib import Path

root = Path(__file__).resolve().parent
df = pd.read_csv(root / 'data' / 'sample_churn.csv')
sample = df.drop(columns=['churn']).iloc[:5]
sample_encoded = pd.get_dummies(sample, drop_first=True)

# Align columns with model training (simple approach: load model and use model.feature_names_in_ if available)
lr = pickle.load(open(root / 'saved_models' / 'logistic_model.pkl','rb'))
# Ensure same columns
def align_features(df, model):
    cols = getattr(model, 'feature_names_in_', None)
    if cols is None:
        cols = df.columns
    for c in cols:
        if c not in df.columns:
            df[c] = 0
    return df[cols]

X_sample = align_features(sample_encoded, lr)
preds = lr.predict(X_sample)
print('Sample predictions (0=not churn, 1=churn):', preds.tolist())
