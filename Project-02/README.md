# Project 2: Data Classification Using AI

**DecodeLabs | Artificial Intelligence Industrial Training Kit — Batch 2026**

A supervised-learning project that builds a K-Nearest Neighbors (KNN)
classifier to identify the species of an Iris flower from four physical
measurements.

## Goal

Build a classification model using a small, well-known dataset, and
evaluate it in a way that goes beyond a single accuracy number.

## Dataset

The [Iris dataset](https://scikit-learn.org/stable/datasets/toy_dataset.html#iris-plants-dataset),
loaded directly from `scikit-learn` (no external download needed):

- 150 samples, perfectly balanced (50 per class)
- 3 classes: *Setosa*, *Versicolor*, *Virginica*
- 4 features: sepal length, sepal width, petal length, petal width (all in cm)
- No missing values

## Approach (IPO Framework)

| Stage | What happens |
|---|---|
| **Input** | Load the Iris dataset into a pandas DataFrame; scale features with `StandardScaler` |
| **Process** | Stratified 80/20 train-test split; train a `KNeighborsClassifier` (K=5) |
| **Output** | Accuracy, confusion matrix, precision/recall/F1 report, and a prediction on one new sample |

Key practices followed:
- **Stratified split** — keeps class balance identical in train and test sets.
- **Scaler fit on training data only** — prevents test-set information from
  leaking into training (data leakage).
- **More than accuracy** — a confusion matrix and F1 score are reported
  since accuracy alone can be misleading, especially on imbalanced data.

## Project Structure

```
.
├── data_classification.py   # main script (run this)
├── requirements.txt         # dependencies
├── README.md
└── LICENSE
```

## How to Run

1. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
2. Run the script:
   ```bash
   python data_classification.py
   ```

## Output

Running the script will:
- Print a dataset summary, split sizes, and evaluation metrics to the console
- Save a confusion matrix plot to `confusion_matrix.png`
- Save the trained model + scaler to `knn_iris_model.joblib`
- Predict the species of one new, unseen flower sample

### Sample results

| Metric | Score |
|---|---|
| Overall Accuracy | ~93% |
| Macro F1-score | ~0.93 |

*(Exact numbers may vary slightly depending on your scikit-learn version.)*

## Tech Stack

- Python 3
- pandas
- scikit-learn
- matplotlib
- joblib

## Author

Internship submission — Project 2, DecodeLabs AI Industrial Training Kit.

## License

This project is licensed under the MIT License — see [LICENSE](LICENSE) for details.
