# Cardiovascular Disease Risk Level Prediction

A machine learning project that predicts the heart disease risk level of a patient as **LOW**, **INTERMEDIARY** or **HIGH**.

> This project is for study only. It is not medical advice.

## Dataset

- **Name:** Cardiovascular Disease Risk Assessment Dataset (CAIR-CVD-2025)
- **Source:** Mendeley Data, DOI 10.17632/d9scg7j8fp.1 (also on Kaggle)
- **Authors:** Nirob, Bishshash, Siam, Haque, Assaduzzaman
- **Data from:** Jamalpur Medical College Hospital, Bangladesh (Jan 2024 to Jan 2025)
- **Licence:** CC BY 4.0
- **Size:** 1,529 patients, 22 columns
- **Answer column (target):** `CVD Risk Level` (HIGH 728, INTERMEDIARY 581, LOW 220)

The raw file `data/CVD_Dataset.csv` is never edited. All cleaning is done in code.

## Data cleaning (preprocessing)

**Files:**

```
data/CVD_Dataset.csv                          Raw data (not edited)
src/preprocess.py                             Cleaning code
notebooks/01_preprocessing.ipynb              Step by step notebook
report/CVD_Cleaned_Readable.csv               Cleaned data (original units)
report/CVD_Cleaned_Model_Ready.csv            Cleaned data (0/1 columns, scaled)
report/screenshots/                           Screenshots of the steps
requirements.txt                              Python packages
```

 Sara Noor (lead) **Steps:**

1. Loaded the data: 1,529 rows and 22 columns.
2. Checked missing values: 1,022 empty cells, and no repeated rows.
3. Dropped 7 columns that repeat other columns or are not patient inputs: CVD Risk Score, Blood Pressure (mmHg), Height (m), BMI, Waist-to-Height Ratio, Blood Pressure Category, Estimated LDL.
4. Kept 14 inputs: 9 number columns and 5 text columns.
5. Split the data into Train (80%, 1,223 rows) and Test (20%, 306 rows). Each risk level has the same share in both parts (stratify). `random_state = 42`.
6. Filled empty numbers with the median (learned from Train only, so Test data stays unseen).
7. Changed the 5 text columns to 0/1 columns (one-hot encoding).
8. Scaled the number columns (StandardScaler).

**Before and after:**

| | Before | After |
|---|---|---|
| Rows | 1,529 | 1,529 (Train 1,223 + Test 306) |
| Columns | 22 | 14 inputs (20 columns after one-hot encoding) |
| Empty cells | 1,022 | 0 |

**Use the cleaning code in your own notebook:**

```python
from src.preprocess import get_preprocessor, get_split

X_train, X_test, y_train, y_test = get_split()
```

## How to run

1. Clone the repository (GitHub Desktop: File > Clone repository).
2. Open the folder in VS Code.
3. In the Terminal, install the packages:
   ```
   python -m pip install -r requirements.txt
   ```
4. Open `notebooks/01_preprocessing.ipynb`, select the Python kernel and click **Run All**.

## Credit

Dataset: Nirob, Bishshash, Siam, Haque, Assaduzzaman. *CAIR-CVD-2025: Cardiovascular Disease Risk Assessment Dataset*. Mendeley Data, V1. DOI 10.17632/d9scg7j8fp.1. Licence CC BY 4.0.
## Umul - EDA (Exploratory Data Analysis)

**My Work:** I worked on the Exploratory Data Analysis (EDA) part of this project.
**My File:** notebooks/02_eda.ipynb

### What I Did
1. Loaded the data and checked its shape and info
2. Checked missing values
3. Checked Risk Count - HIGH risk vs LOW risk patients
4. Created graphs for Age, Cholesterol, Smoking and Diabetes
5. Used a Heatmap to check which feature is most connected to risk

### Key Findings
- HIGH risk patients are mostly older in age.
- HIGH risk patients have higher cholesterol as compared to LOW risk patients.
- HIGH risk is more common in smokers.
- HIGH risk is more common in diabetic patients.

### Tools Used
Python, Pandas, Matplotlib, Seaborn, Jupyter Notebook