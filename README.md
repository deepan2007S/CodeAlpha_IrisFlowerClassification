# Task 1: Iris Flower Classification

![Python](https://img.shields.io/badge/Python-3.10%2B-blue) ![Scikit-learn](https://img.shields.io/badge/Scikit--learn-ML-orange) ![Task](https://img.shields.io/badge/CodeAlpha-Task%201-success)

Multi-class classification project for the **CodeAlpha Data Science Internship** that predicts Iris flower species (`setosa`, `versicolor`, `virginica`) from four botanical measurements using Scikit-learn.

## Project Structure

```text
CodeAlpha_IrisFlowerClassification/
├── data/
│   └── iris.csv                                # Official Fisher Iris dataset (150 rows)
├── outputs/
│   ├── 01_species_distribution_and_features.png
│   ├── 02_pairplot_features.png
│   ├── 03_correlation_heatmap.png
│   ├── 04_model_comparison.png
│   ├── 05_confusion_matrix_and_importance.png
│   ├── best_iris_model.pkl                     # Serialized best Scikit-learn pipeline
│   └── metrics.json                            # Verified evaluation metrics
├── iris_classification.ipynb                   # Interactive Jupyter notebook
├── iris_classification.py                      # End-to-end reproducible pipeline
├── requirements.txt
└── README.md
```

## Dataset Summary

- **Source:** `sklearn.datasets.load_iris()` (exported to `data/iris.csv`)
- **Records:** 150 flowers (balanced: 50 `setosa`, 50 `versicolor`, 50 `virginica`)
- **Missing values:** 0 (`1` duplicate measurement row noted during EDA)
- **Features:** `sepal_length_cm`, `sepal_width_cm`, `petal_length_cm`, `petal_width_cm`

## Model Benchmark (80/20 Stratified Split + 5-Fold Stratified CV)

| Model | 5-Fold CV Accuracy | CV Std | Test Accuracy | Test Macro F1 |
| --- | ---: | ---: | ---: | ---: |
| **Support Vector Machine (RBF, calibrated)** | **96.67%** | ±1.67% | **96.67%** | **0.9666** |
| Logistic Regression | 95.83% | ±2.64% | 93.33% | 0.9333 |
| K-Nearest Neighbors (`k=5`) | 95.83% | ±2.64% | 93.33% | 0.9327 |
| Random Forest | 95.00% | ±3.12% | 90.00% | 0.8997 |
| Decision Tree (`max_depth=4`) | 94.17% | ±2.04% | 93.33% | 0.9333 |

### Confusion Matrix — Best Model (Support Vector Machine)

| Actual \ Predicted | setosa | versicolor | virginica |
| --- | ---: | ---: | ---: |
| **setosa** | 10 | 0 | 0 |
| **versicolor** | 0 | 9 | 1 |
| **virginica** | 0 | 0 | 10 |

- `setosa`: Precision `1.0000`, Recall `1.0000`, F1 `1.0000`
- `versicolor`: Precision `1.0000`, Recall `0.9000`, F1 `0.9474`
- `virginica`: Precision `0.9091`, Recall `1.0000`, F1 `0.9524`

## Key Insights

1. **Petal dimensions drive classification:** Random Forest Gini importances rank **Petal Length (`0.4540`)** and **Petal Width (`0.4140`)** as ~87% of total predictive power, compared with Sepal Length (`0.1152`) and Sepal Width (`0.0168`).
2. **`setosa` is linearly separable:** Every model separates `setosa` cleanly; the single test error occurs on the well-known overlap region between `versicolor` and `virginica`.
3. **Sample unseen flower predictions (SVM):**
   - `(5.1, 3.5, 1.4, 0.2)` → `setosa` (`98.3%` confidence)
   - `(6.0, 2.9, 4.5, 1.5)` → `versicolor` (`87.4%` confidence)
   - `(6.9, 3.1, 5.4, 2.1)` → `virginica` (`96.9%` confidence)

## Visual Results

| EDA Overview | Model Comparison | Confusion Matrix & Feature Importance |
| --- | --- | --- |
| ![EDA](outputs/01_species_distribution_and_features.png) | ![Model Comparison](outputs/04_model_comparison.png) | ![Confusion Matrix](outputs/05_confusion_matrix_and_importance.png) |

## How to Run

```bash
pip install -r requirements.txt
python iris_classification.py
```

Or open `iris_classification.ipynb` in Jupyter Notebook / JupyterLab / Google Colab and run all cells.
