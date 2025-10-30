
# Customer Churn Prediction - Project Pack

Tools used: Python, scikit-learn, XGBoost (optional), Pandas

Contents:
- data/sample_churn.csv : synthetic telecom churn dataset (N=3000)
- train.py : trains Logistic Regression and GBM/XGBoost, saves models in saved_models/
- predict.py : example inference script
- requirements.txt : dependencies
- training_report.txt : generated after running train.py
- demo_instructions.txt : suggestions to record demo and upload to LinkedIn

How to use:
1. Create a virtual environment and install dependencies:
   ```
   python -m venv .venv
   source .venv/bin/activate   # or .venv\Scripts\activate on Windows
   pip install -r requirements.txt
   ```
2. Train models:
   ```
   python train.py
   ```
   This will create `saved_models/logistic_model.pkl` and `saved_models/gbm_model.pkl` and `training_report.txt`.
3. Run predictions:
   ```
   python predict.py
   ```

Notes:
- `train.py` will use XGBoost if installed; otherwise it falls back to scikit-learn's GradientBoostingClassifier.
- Replace `data/sample_churn.csv` with your real dataset (keep a 'churn' column as target).
- The synthetic dataset is for demo / upload purposes only. Replace it with the real telecom dataset when available.

Good luck with your submission — link the demo video in your README when you upload!
