# Cardiovascular Disease (CVD) Risk Prediction

A machine learning project that predicts cardiovascular disease risk
into three classes: **LOW**, **INTERMEDIARY**, and **HIGH**.

## Overview

This project builds and compares two classification models:

- **Baseline Model**: A simple model used as a starting point.
- **Best Model**: The selected/tuned model with better performance.

The final model is saved as a pipeline, so preprocessing and prediction
happen together in a single step.

## Dataset

- **Features:** 14
- **Target Classes:** LOW, INTERMEDIARY, HIGH
- **Test Set:** 306 samples
    - LOW: 44
    - INTERMEDIARY: 116
    - HIGH: 146

The dataset is imbalanced, with far fewer LOW samples than HIGH samples.
This makes the LOW class the hardest to predict.

## Project Structure

```text
cvd-risk-prediction/
├── data/                  # Dataset files
├── model/
│   ├── baseline.pkl       # Baseline model
│   └── pipeline.pkl       # Best model pipeline
├── notebooks/
│   ├── 04_evaluation.ipynb
│   ├── confusion_matrix.png
│   └── model_comparison.png
├── report/
│   └── screenshots/       # Step-by-step screenshots
├── src/
│   └── preprocess.py      # Data loading and train/test split
├── requirements.txt
└── README.mdInstallationbashpip install pandas scikit-learn==1.10.0 matplotlib seaborn joblibNote: The saved models were trained with scikit-learn 1.10.0.
Using an older version may cause errors while loading pipeline.pkl.Usagepythonimport joblib
from src.preprocess import get_split

# Load the best model
model = joblib.load("model/pipeline.pkl")

# Load test data
X_train, X_test, y_train, y_test = get_split()

# Predict
predictions = model.predict(X_test)
print(predictions[:10])ResultsModelAccuracyF1 WeightedF1 MacroBaseline0.64050.61390.5404Best0.66010.64080.5749Per-Class Results (Best Model)ClassPrecisionRecallF1-ScoreSupportLOW0.350.160.2244INTERMEDIARY0.600.720.66116HIGH0.790.770.76146Confusion Matrix
Confusion Matrix
Model Comparison
Model Comparison
Conclusion
The Best model outperformed the Baseline model. Accuracy improved from
0.6405 to 0.6601, and weighted F1-score improved from 0.6139 to 0.6408.
The model performs best on the HIGH class and reasonably well on
INTERMEDIARY. The LOW class remains difficult, with recall of only 0.16,
because most LOW cases are predicted as INTERMEDIARY or HIGH. This is
likely due to class imbalance.
Future Work
Use class weighting or resampling techniques such as SMOTECollect more data for the LOW classTry other algorithms and hyperparameter tuningDeploy the model as a web applicationTechnologies Used
Python pandas scikit-learn matplotlib seaborn joblib Jupyter Notebook