# Lab 4 – Adult Census Income Classification Pipeline

## 1. Goal

The goal of this laboratory was to develop a reproducible machine learning pipeline using the Adult Census Income dataset.

The task was to predict whether an individual's annual income is greater than $50,000 or less than or equal to $50,000.

The laboratory focused on:
- Data exploration and quality assessment.
- Handling missing values and duplicate records.
- Data preprocessing and feature engineering.
- Training and evaluating a Logistic Regression model.
- Comparing model performance with and without engineered features.
- Ensuring reproducibility and preventing data leakage.

## 2. Method

### 2.1 Dataset

The Adult Census Income dataset was obtained using the `fetch_openml` function.

The original dataset contained:
- 48,842 rows.
- 15 columns.
- Target variable: `class`.
- Two target classes: `<=50K` and `>50K`.

### 2.2 Data Splitting

The dataset was divided into training and testing sets using a stratified 70/30 split.

The following settings were used:
- Training data: 70%.
- Testing data: 30%.
- Random state: 42.
- Stratification: Target variable (`class`).

The split produced:
- Training set: 34,189 rows before duplicate removal.
- Testing set: 14,653 rows.

Stratification was used to maintain approximately the same class proportions in both datasets.

### 2.3 Data Quality Assessment

The dataset was examined for missing values, duplicate records, and conflicting labels.

Missing values were identified in the following training columns:

| Column | Missing values |
|---|---:|
| workclass | 1,926 |
| occupation | 1,936 |
| native-country | 590 |

Duplicate feature rows were also identified:
- Training set: 26 duplicate rows.
- Testing set: 5 duplicate rows.

After removing duplicate training records, 34,163 training rows remained.

A label-quality audit identified 2 conflicting-label rows in the cleaned split. The full dataset audit identified 5 groups containing 10 rows with conflicting labels.

### 2.4 Data Preprocessing

The preprocessing pipeline included:

- Numerical missing values were handled using median imputation.
- Categorical missing values were handled using most-frequent imputation.
- Numerical features were clipped using the 1st and 99th percentiles calculated from training data.
- Numerical features were standardized using `StandardScaler`.
- Categorical features were converted using `OneHotEncoder(handle_unknown='ignore')`.

The preprocessing steps were fitted using training data to avoid data leakage into the testing set.

### 2.5 Feature Engineering

Two additional features were created:

1. `capital_net`: Represents the net capital gain or loss.
2. `hours_per_age`: Represents the relationship between weekly working hours and age.

The purpose of feature engineering was to provide additional information that could help the model identify patterns related to income.

### 2.6 Model Training

Logistic Regression was used as the classification algorithm.

Two experiments were conducted:

- Model 1: Logistic Regression without engineered features.
- Model 2: Logistic Regression with engineered features.

The models were evaluated using accuracy and F1-score.

## 3. Results

### 3.1 Model Performance Comparison

| Model | Accuracy | F1-score |
|---|---:|---:|
| Without engineered features | 85.42% | 66.07% |
| With engineered features | 85.81% | 67.06% |

The model using engineered features achieved slightly better performance in both accuracy and F1-score.

### 3.2 Results Interpretation

The addition of `capital_net` and `hours_per_age` improved the model's accuracy from approximately 85.42% to 85.81%.

The F1-score also increased from approximately 66.07% to 67.06%.

This indicates that feature engineering helped the model improve its classification performance.

### 3.3 Generated Artifacts

The laboratory produced the following outputs:

- `data_card.md`: Dataset description and quality information.
- `validation_report`: Validation results.
- `label_quality_report`: Label consistency assessment.
- `model_comparison.csv`: Comparison of model performance.
- `preprocessor.joblib`: Saved preprocessing pipeline.
- `sha256_hashes.txt`: File hashes for reproducibility.

## 4. Conclusions

1. **Data quality is important:** Missing values, duplicate records, and conflicting labels need to be examined before training a machine learning model. These issues can affect the reliability of the results.

2. **Feature engineering can improve model performance:** Adding `capital_net` and `hours_per_age` resulted in improvements in both accuracy and F1-score compared with the model without engineered features.

3. **Reproducibility and data leakage prevention matter:** Using a fixed random state, stratified splitting, and preprocessing fitted on training data helped make the experiment more reliable and reproducible.

## 5. Limitations

- The experiment used Logistic Regression, so other classification algorithms were not evaluated in this comparison.
- The improvement from feature engineering was relatively small.
- The dataset may contain biases and limitations that affect how well the model generalizes to other populations.
- The results depend on the selected dataset and experimental setup.

