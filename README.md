# Credit Card Fraud Detection using Machine Learning and Genetic Algorithm Feature Selection

## Objective

This project investigates whether **Genetic Algorithm (GA) feature selection** can improve the performance of machine learning models for detecting fraudulent credit card transactions. The study compares baseline models, SMOTE oversampling, and GA-selected feature subsets across multiple classifiers to evaluate their impact on fraud detection performance.

## Overview

This project implements a machine learning pipeline for detecting fraudulent credit card transactions using the European Credit Card Fraud Detection dataset.

The project evaluates the impact of:

- Baseline machine learning models
- SMOTE oversampling
- Genetic Algorithm (GA) based feature selection
- Multiple classifiers

The goal was to reproduce and evaluate claims from published work suggesting that Genetic Algorithm feature selection significantly improves fraud detection performance.

---
## Dataset

This project uses the **Credit Card Fraud Detection** dataset published by the Machine Learning Group (MLG) of Université Libre de Bruxelles and available on Kaggle.

**Dataset characteristics:**

- **284,807** transactions
- **492** fraudulent transactions (0.17%)
- **30** numerical input features
  - `V1`–`V28` (PCA-transformed features)
  - `Time`
  - `Amount`
- Binary target:
  - `0` = Legitimate transaction
  - `1` = Fraudulent transaction

> **Note:** The dataset is not included in this repository because it exceeds GitHub's file size limit.

Download the dataset from Kaggle:
- https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud

After downloading, place the file in the following directory:

```text
data/
└── creditcard.csv
```
---

## Project Structure



```
fraud-detection/
│
├── data/
│   └── creditcard.csv          # Download separately (not tracked by Git)
│
├── results/
│   ├── charts/
│   │   ├── baseline/
│   │   ├── oversampling/
│   │   ├── feature_selection_oversampling_1/
│   │   ├── feature_selection_oversampling_2/
│   │   ├── feature_selection_oversampling_3/
│   │   ├── feature_selection_oversampling_4/
│   │   └── feature_selection_oversampling_5/
│   │   
│   └── metrics/
│       ├── baseline.csv
│       ├── oversampling.csv
│       ├── feature_selection_oversampling_1.csv
│       ├── feature_selection_oversampling_2.csv
│       ├── feature_selection_oversampling_3.csv
│       ├── feature_selection_oversampling_4.csv
│       └── feature_selection_oversampling_5.csv
│   
├── fraud_detection.ipynb
├── requirements.txt
├── README.md
└── .gitignore
```

---

## Workflow

The experimental pipeline consists of the following steps:

1. Load dataset
2. Train/Test split
3. Feature scaling
4. Optional Genetic Algorithm feature selection
5. SMOTE oversampling (training set only)
6. Model training
7. Model evaluation

The classifiers evaluated are:

- Random Forest
- Artificial Neural Network (ANN)
- Decision Tree
- Logistic Regression
- Naive Bayes

---

## Evaluation Metrics

The following metrics are reported:

- Accuracy
- Precision
- Recall
- F1-score
- ROC-AUC

---

## Experimental Results

The study evaluated five machine learning classifiers under three experimental settings:

1. **Baseline** (original dataset)
2. **SMOTE Oversampling**
3. **Genetic Algorithm (GA) Feature Selection with SMOTE**

Performance was assessed using Accuracy, Precision, Recall, F1-score, and ROC-AUC.

### Results Summary

The experiments produced the following key observations:

- **Random Forest** consistently achieved the best overall performance across all experiments.
- The **baseline Random Forest** obtained the highest **F1-score (84.53%)** and **Precision (95.73%)**, making it the best-performing model for this dataset.
- Applying **SMOTE oversampling** improved the Random Forest's **Recall (75.68% → 78.38%)** and **ROC-AUC (0.878 → 0.892)**, indicating better detection of fraudulent transactions. However, this came at the cost of lower Precision (95.73% → 89.23%) and a slight decrease in F1-score (84.53% → 83.45%).
- **Logistic Regression** benefited from SMOTE by achieving the highest Recall (87.84%) among all models, but its extremely low Precision (6.45%) resulted in many false positives.
- **Naive Bayes** consistently produced high Recall but suffered from very poor Precision, making it unsuitable for practical fraud detection despite its ability to detect many fraudulent transactions.
- Across all five **GA Feature Selection** experiments, model performance declined substantially. Random Forest accuracy dropped from approximately **99.95%** to **93–94%**, while Precision and F1-score decreased significantly.
- None of the GA-generated feature subsets outperformed the baseline models, suggesting that the original PCA-transformed feature space already contains highly informative features.

### Baseline Results

| Model | Accuracy | Precision | Recall | F1-score | ROC-AUC |
|-------|---------:|----------:|-------:|---------:|--------:|
| Random Forest | **99.95%** | **95.73%** | **75.68%** | **84.53%** | 0.878 |
| ANN | 99.95% | 93.97% | 73.65% | 82.58% | 0.868 |
| Decision Tree | 99.92% | 77.86% | 73.65% | 75.69% | 0.868 |
| Logistic Regression | 99.91% | 85.05% | 61.49% | 71.37% | 0.807 |
| Naive Bayes | 97.80% | 6.04% | **80.41%** | 11.24% | **0.891** |

### SMOTE Oversampling Results

| Model | Accuracy | Precision | Recall | F1-score | ROC-AUC |
|-------|---------:|----------:|-------:|---------:|--------:|
| Random Forest | **99.95%** | **89.23%** | 78.38% | **83.45%** | **0.892** |
| ANN | 99.91% | 71.79% | 75.68% | 73.68% | 0.878 |
| Decision Tree | 99.71% | 34.08% | 72.30% | 46.32% | 0.860 |
| Logistic Regression | 97.77% | 6.45% | **87.84%** | 12.02% | **0.928** |
| Naive Bayes | 97.62% | 5.77% | 83.11% | 10.78% | 0.904 |

### GA Feature Selection Results

Five GA-generated feature subsets were evaluated using the same classifiers after SMOTE oversampling.

The experiments consistently showed that:

- Random Forest remained the strongest classifier within each feature subset.
- All classifiers experienced substantial reductions in Precision and F1-score.
- Random Forest accuracy decreased to approximately **93–94%**, with F1-scores below **2%** across all feature subsets.
- The remaining classifiers showed similar performance degradation.
- No GA-generated feature subset improved upon the baseline or SMOTE-only experiments.

These results indicate that, for this dataset, Genetic Algorithm feature selection removed informative PCA-derived features rather than improving model generalization.

## Discussion

The experiments demonstrate that **Random Forest** consistently outperformed the other evaluated classifiers across all experimental settings. The baseline model achieved the highest overall F1-score, indicating that the original PCA-transformed feature space already provides strong discriminatory power for fraud detection.

Applying **SMOTE oversampling** increased recall and ROC-AUC, allowing the model to identify a larger proportion of fraudulent transactions. However, this improvement came with a slight reduction in precision and F1-score, illustrating the common trade-off between detecting more fraud cases and introducing additional false positives.

Contrary to expectations, **Genetic Algorithm (GA) feature selection** did not improve model performance. Across all five GA-generated feature subsets, the evaluated classifiers experienced substantial reductions in precision, F1-score, and overall predictive performance. This suggests that the original feature set already contains highly informative representations, and removing features through GA resulted in the loss of useful information.

Overall, the findings indicate that for this dataset, optimizing the learning algorithm and addressing class imbalance are more effective strategies than applying feature selection.

---

## Requirements

Install dependencies:

```bash
pip install -r requirements.txt
```

---

## Running

Launch Jupyter Notebook:

```bash
jupyter notebook
```

Open:

```
fraud_detection.ipynb
```

Run all cells sequentially.

---

## Key Findings

- Baseline Random Forest achieved the best overall performance.
- SMOTE effectively mitigated class imbalance.
- Genetic Algorithm feature selection did not improve model performance.
- The computational cost of GA was not justified by the observed predictive performance.

---

## Future Work

Potential improvements include:

- Multi-objective GA optimization
- Fitness based on F1-score or PR-AUC instead of Accuracy
- Cross-validation inside the GA fitness function
- Hyperparameter optimization
- Evaluation on additional fraud detection datasets

---

## License

This project is intended for educational and research purposes.
