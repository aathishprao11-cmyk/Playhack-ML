🏆 Playhack-ML: Athlete Injury Prediction
This repository contains an end-to-end machine learning pipeline built for the Playhack ML hackathon on Unstop. The objective is to analyze wearable fitness data (sleep, heart rate, daily activity, training sessions) to predict athlete injuries, estimate the onset day of the injury, and forecast the recovery duration.

📁 Repository Structure
hackathon_model.py: The core machine learning pipeline containing data preprocessing, feature engineering, cross-validation, model training, and submission generation.

compress.py: A utility script used to safely compress massive dataset files into .gz format to save local storage space without breaking pandas data-loading.

submission.csv: The final output file containing the generated predictions for the test dataset.

⚙️ Dataset Setup Instructions
Due to GitHub's file size limits, the raw datasets are not included in this repository. To run this code locally, you must download the datasets and structure them exactly as follows:

Create two folders in the root directory of this project named exactly train dataset and test dataset.

Extract the downloaded CSV files into their respective folders.

CRITICAL FIX: Ensure no files have (1) appended to their names. If your browser renamed duplicates upon downloading (e.g., hourlyCalories_merged(1).csv), you must rename them back to the standard format (e.g., hourlyCalories_merged.csv) or the script will fail to load them.

🚀 How to Run
Install dependencies: Ensure you have Python installed, then install the required packages by running:
pip install pandas numpy xgboost lightgbm scikit-learn imbalanced-learn matplotlib joblib

Execute the pipeline: Run the main script from your terminal:
python hackathon_model.py

Outputs: The script will automatically output a top_feature_sanity_check.png graph, save three trained .pkl models to the directory, and generate the final submission.csv.

🧠 Pipeline Methodology
Feature Engineering: Calculated advanced sports science metrics including Acute:Chronic Workload Ratio (ACWR), Foster's Load Monotony/Strain, and sleep debt over a rolling 30-day observation window.

Classification (Injury Prediction): Utilized a stacked meta-model ensemble combining XGBoost, LightGBM, and SMOTE-enhanced XGBoost to handle the heavily imbalanced injury labels.

Regression (Onset & Recovery): Trained XGBoost regressors strictly on the subset of injured athletes, employing targeted feature pruning and a custom global-mean baseline to validate true model skill via Stratified K-Fold Cross Validation.
