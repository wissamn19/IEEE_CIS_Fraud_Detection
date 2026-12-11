# Fraud Detection on IEEE-CIS Transactions

A PyTorch neural network that flags fraudulent online transactions, built on top of a full data-treatment pipeline. A Streamlit app walks through every step of the project, from loading the data to tuning the decision threshold.

## The problem

Given an online transaction, predict whether it is fraud (`isFraud` = 1) or legit (0). This is a binary classification problem with three difficulties:

- **Heavy imbalance:** only about 3.5% of transactions are fraud. A model that always answers "legit" reaches 96.5% accuracy and catches no fraud, so accuracy is not a useful metric here.
- **Masked features:** most of the 394 columns are anonymized, so they can only be judged by their statistics.
- **Missing values:** many columns are mostly empty.

## Dataset

[IEEE-CIS Fraud Detection](https://www.kaggle.com/c/ieee-fraud-detection) (Kaggle). The data is **not included** in this repository: it is large and Kaggle competition data should not be redistributed. To reproduce the results:

1. Join the competition on Kaggle and accept the rules.
2. Download `train_transaction.csv` from the Data tab.
3. Place it in the `data/` folder (the `.zip` works too).

This project uses the first 200,000 rows of `train_transaction.csv`.

## Results

Evaluated on a held-out test set (20% of the rows, random split):

| Metric | Model | Random model |
|---|---|---|
| ROC-AUC | 0.938 | 0.50 |
| PR-AUC | 0.670 | 0.035 (the fraud rate) |

PR-AUC is about 18 times the random baseline.

The decision threshold trades fraud caught (recall) against false alarms (precision). These numbers come from an earlier run of the same pipeline (batch size 3,000; ROC-AUC 0.931, PR-AUC 0.626):

| Threshold | Precision | Recall |
|---|---|---|
| 0.3 | 12.4% | 90.6% |
| 0.5 | 23.4% | 80.4% |
| 0.7 | 38.8% | 70.2% |
| 0.9 | 71.3% | 51.2% |

### A debugging lesson

The first version of the network scored a ROC-AUC of about 0.53, which is no better than guessing. The cause was in the data, not the model: after IQR clipping, 224 of 482 feature columns had become constant, and one column had values around 1.6 million. Clipping only the columns with IQR > 0 and fixing the feature list raised ROC-AUC from 0.53 to 0.93.

## Pipeline

1. **Load** the first 200k rows and downcast to float32 / int32 to save memory.
2. **Split first** (80% train / 20% test), so every statistic below comes from train only. No test information leaks into training.
3. **Outliers:** IQR clipping with train bounds. Columns with IQR = 0 are skipped, because clipping would turn them into a constant.
4. **Missing values:** median for strongly skewed numeric columns (|skewness| > 1), mean for the others, mode for categorical columns, all computed on train.
5. **Duplicates:** repeated `TransactionID` rows are removed. Rows that only look alike are kept, since repeated charges can be a fraud signal.
6. **Encoding:** one-hot encoding; the 10 most frequent purchaser email domains are kept and the rest grouped as "other"; test columns are aligned to train.
7. **Scaling:** Z-score fitted on train. Constant columns are removed and values are capped at 5 standard deviations.

## Model

- Two hidden layers (64 and 32 units) with BatchNorm, Dropout (0.3) and ReLU, and a sigmoid output
- Binary cross-entropy where each fraud row is weighted by the class ratio (about 27), to handle the imbalance
- Adam optimizer (learning rate 0.001), mini-batches of 3,000 rows
- Metrics: ROC-AUC, PR-AUC, precision and recall at a chosen threshold (not accuracy)

## Run it

```bash
pip install -r requirements.txt
```

**Notebook:** open `notebooks/IEEE_Fraud_Detection.ipynb` and run the cells in order.

**Streamlit app** (shows every step, trains the model and explores the results):

```bash
python -m streamlit run app.py
```

Put the Kaggle file in `data/` first. The sidebar lets you choose how many rows to use (more rows = closer to the notebook results, but slower).

## Demo

Explore the Fraud Detection app in action!

![Fraud Detection App Demo](demo/detection_app.mp4)

### What you can explore
- Dataset exploration and statistics
- Data preprocessing step by step
- Neural network architecture and training
- Model evaluation (ROC-AUC, PR-AUC, Precision, Recall)
- Interactive fraud prediction and threshold selection

**Live App:** [Try the Streamlit Demo](https://ieeefrauddetection.streamlit.app/)

## Project structure

```
app.py                  Streamlit app: every pipeline step, training, results
notebooks/              The project notebook
data/                   Put the Kaggle file here (not tracked by git)
requirements.txt
```

## Limitations

- The split is random, as in the course material. Real fraud detection predicts the future from the past, so a time-based split would be a stricter test and would likely score lower.
- Only 200k of the 590k rows are used, and the identity table is not used.
- The decision threshold was chosen by looking at the test set. A validation set would be cleaner.
- No hyperparameter search was run.

## Possible next steps

- Time-based train/test split
- A tree-based baseline (for example LightGBM) to compare with the network
- Choose the threshold on a validation set, using a cost assumption
- Add the identity table and frequency-encode the card and address columns
