import copy
import os
import subprocess
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
import torch
from sklearn.metrics import (average_precision_score, confusion_matrix,
                             precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

st.set_page_config(page_title="Fraud detection - all steps", layout="wide")

DROP = ["isFraud", "TransactionID", "TransactionDT"]


# ------------------------------------------------------------------ model
class FraudModel(nn.Module):
    def __init__(self, n_features):
        super().__init__()
        self.hiddenlayer1 = nn.Linear(n_features, 64)
        self.bn1 = nn.BatchNorm1d(64)
        self.hiddenlayer2 = nn.Linear(64, 32)
        self.bn2 = nn.BatchNorm1d(32)
        self.outputlayer = nn.Linear(32, 1)
        self.dropout = nn.Dropout(0.3)
        self.relu = nn.ReLU()
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        x = self.relu(self.dropout(self.bn1(self.hiddenlayer1(x))))
        x = self.relu(self.dropout(self.bn2(self.hiddenlayer2(x))))
        return self.sigmoid(self.outputlayer(x))


# ---------------------------------------------------------- dataset download
@st.cache_resource(show_spinner="Downloading IEEE-CIS transaction data from Kaggle...")
def ensure_dataset():
    data_dir = Path("data")
    csv_path = data_dir / "train_transaction.csv"
    zip_path = data_dir / "train_transaction.csv.zip"
    data_dir.mkdir(parents=True, exist_ok=True)

    if csv_path.exists():
        return str(csv_path)
    if zip_path.exists():
        with zipfile.ZipFile(zip_path) as archive:
            archive.extract("train_transaction.csv", data_dir)
        return str(csv_path)

    token = st.secrets.get("KAGGLE_API_TOKEN", "")
    if not token:
        raise RuntimeError(
            "KAGGLE_API_TOKEN is missing. Add it in Streamlit Cloud > Settings > Secrets."
        )

    env = os.environ.copy()
    env["KAGGLE_API_TOKEN"] = token

    subprocess.run(
        [
            "kaggle", "competitions", "download",
            "-c", "ieee-fraud-detection",
            "-f", "train_transaction.csv",
            "-p", str(data_dir),
        ],
        check=True,
        env=env,
    )

    if not zip_path.exists():
        raise FileNotFoundError(
            f"Kaggle download completed but {zip_path} was not found."
        )

    with zipfile.ZipFile(zip_path) as archive:
        archive.extract("train_transaction.csv", data_dir)

    return str(csv_path)


# --------------------------------------------------------------- pipeline
@st.cache_resource(show_spinner="Running the data pipeline...")
def run_pipeline(path, nrows):
    info = {}

    # 1. load
    df = pd.read_csv(path, nrows=nrows)
    mem_before = df.memory_usage(deep=True).sum() / 1e6
    f = df.select_dtypes("float64").columns
    df[f] = df[f].astype("float32")
    i = df.select_dtypes("int64").columns
    df[i] = df[i].astype("int32")
    info["load"] = {
        "shape": df.shape,
        "fraud_rate": float(df["isFraud"].mean()),
        "mem_before": float(mem_before),
        "mem_after": float(df.memory_usage(deep=True).sum() / 1e6),
        "head": df.iloc[:5, :12],
    }

    # 2. explore
    miss = df.isna().mean().sort_values(ascending=False)
    cat_cols_raw = list(df.select_dtypes(exclude="number").columns)
    info["explore"] = {
        "n_num": int(df.select_dtypes("number").shape[1]),
        "n_cat": len(cat_cols_raw),
        "cat_cols": cat_cols_raw,
        "top_missing": (miss.head(15) * 100).round(1),
        "n_over_50": int((miss > 0.5).sum()),
        "amt": df["TransactionAmt"].describe(),
    }

    # 3. split (before anything is computed from the data)
    train, test = train_test_split(df, train_size=0.8, shuffle=True, random_state=42)
    info["split"] = {
        "n_train": len(train), "n_test": len(test),
        "fraud_train": float(train["isFraud"].mean()),
        "fraud_test": float(test["isFraud"].mean()),
    }
    del df

    # 4. outliers (IQR clipping, statistics from train only)
    train, test = train.copy(), test.copy()
    amt_before = train["TransactionAmt"].describe()
    num = [c for c in train.select_dtypes("number").columns
           if train[c].nunique() > 10 and c not in ("TransactionID", "TransactionDT")]
    Q1, Q3 = train[num].quantile(0.25), train[num].quantile(0.75)
    IQR = Q3 - Q1
    keep = IQR[IQR > 0].index
    lo, hi = (Q1 - 1.5 * IQR)[keep], (Q3 + 1.5 * IQR)[keep]
    sub = train[keep]
    clipped_share = float(((sub < lo) | (sub > hi)).to_numpy().mean() * 100)
    train[keep] = train[keep].clip(lower=lo, upper=hi, axis=1)
    test[keep] = test[keep].clip(lower=lo, upper=hi, axis=1)
    info["outliers"] = {
        "n_checked": len(num), "n_clipped": len(keep),
        "n_skipped": len(num) - len(keep), "clipped_share": clipped_share,
        "amt_before": amt_before, "amt_after": train["TransactionAmt"].describe(),
    }

    # 5. missing values (train statistics only)
    na_before = int(train.isna().sum().sum())
    num_cols = train.select_dtypes("number").columns
    cat_cols = train.select_dtypes(exclude="number").columns
    skew = train[num_cols].skew()
    fill, n_med, n_mean = {}, 0, 0
    for c in num_cols:
        if abs(skew[c]) > 1:
            v = train[c].median()
            n_med += 1
        else:
            v = train[c].mean()
            n_mean += 1
        fill[c] = 0.0 if pd.isna(v) else v
    for c in cat_cols:
        m = train[c].mode()
        fill[c] = m.iloc[0] if len(m) else "missing"
    train = train.fillna(fill)
    test = test.fillna(fill)
    info["missing"] = {
        "na_before": na_before,
        "na_after": int(train.isna().sum().sum() + test.isna().sum().sum()),
        "n_median": n_med, "n_mean": n_mean, "n_mode": len(cat_cols),
    }

    # 6. duplicates
    dup_train = int(train["TransactionID"].duplicated().sum())
    dup_test = int(test["TransactionID"].duplicated().sum())
    train = train.drop_duplicates(subset="TransactionID")
    test = test.drop_duplicates(subset="TransactionID")
    info["duplicates"] = {"train": dup_train, "test": dup_test}

    # 7. encoding
    enc_cols = list(train.select_dtypes(exclude="number").columns)
    shape_before = train.shape
    top = train["P_emaildomain"].value_counts().head(10).index
    for d in (train, test):
        d["P_emaildomain"] = d["P_emaildomain"].where(d["P_emaildomain"].isin(top), "other")
    train = pd.get_dummies(train, columns=enc_cols, dtype="int8")
    test = pd.get_dummies(test, columns=enc_cols, dtype="int8")
    test = test.reindex(columns=train.columns, fill_value=0)
    info["encoding"] = {
        "cat_cols": enc_cols, "shape_before": shape_before,
        "shape_after": train.shape, "top_domains": list(top),
    }

    # 8. scaling (Z-score, fit on train only)
    num_cols = train.select_dtypes("number").columns.drop(DROP, errors="ignore")
    scale_cols = [c for c in num_cols if train[c].nunique() > 2]
    amt_raw = train["TransactionAmt"].to_numpy().copy()
    scaler = StandardScaler()
    train[scale_cols] = scaler.fit_transform(train[scale_cols])
    test[scale_cols] = scaler.transform(test[scale_cols])
    amt_scaled = train["TransactionAmt"].to_numpy().copy()

    # 9. features for the network
    features = [c for c in train.columns if c not in DROP]
    const = [c for c in features if train[c].std() == 0]
    features = [c for c in features if c not in const]
    X_train = np.clip(train[features].to_numpy(dtype="float32"), -5, 5)
    X_test = np.clip(test[features].to_numpy(dtype="float32"), -5, 5)
    y_train = train["isFraud"].to_numpy(dtype="float32")
    y_test = test["isFraud"].to_numpy(dtype="float32")
    info["scaling"] = {
        "n_scaled": len(scale_cols), "n_const": len(const),
        "n_features": len(features),
        "amt_raw": amt_raw, "amt_scaled": amt_scaled,
    }
    return info, X_train, y_train, X_test, y_test


# --------------------------------------------------------------- training
def train_model(X, y, X_test, key, max_epochs, patience, batch_size, lr, bar, log):
    torch.manual_seed(42)
    idx_tr, idx_val = train_test_split(np.arange(len(X)), test_size=0.15,
                                       random_state=42, stratify=y)
    X_tr, y_tr = torch.from_numpy(X[idx_tr]), torch.from_numpy(y[idx_tr])
    X_val, y_val = torch.from_numpy(X[idx_val]), y[idx_val]

    model = FraudModel(X.shape[1])
    pos_weight = (y_tr == 0).sum().item() / max((y_tr == 1).sum().item(), 1)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    batch_size = max(2, min(batch_size, len(X_tr) // 2))
    loader = DataLoader(TensorDataset(X_tr, y_tr), batch_size=batch_size,
                        shuffle=True, drop_last=True)

    losses, accs, vals = [], [], []
    best_score, best_state, best_epoch, wait = -1.0, None, 0, 0
    stopped = max_epochs - 1

    for epoch in range(max_epochs):
        model.train()
        total, nb, correct, seen = 0.0, 0, 0, 0
        for xb, yb in loader:
            out = model(xb).squeeze(1)
            per_sample = nn.functional.binary_cross_entropy(out, yb, reduction="none")
            weights = torch.where(yb == 1, pos_weight, 1.0)
            loss = (per_sample * weights).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += loss.item()
            nb += 1
            correct += ((out > 0.5).float() == yb).sum().item()
            seen += len(yb)
        losses.append(total / nb)
        accs.append(correct / seen)

        model.eval()
        with torch.inference_mode():
            pv = model(X_val).squeeze(1).numpy()
        score = average_precision_score(y_val, pv)
        vals.append(score)
        log.write(f"Epoch {epoch}: loss {losses[-1]:.4f} | accuracy {accs[-1]:.4f} "
                  f"| validation PR-AUC {score:.4f}")
        bar.progress((epoch + 1) / max_epochs)

        if score > best_score:
            best_score, best_epoch, wait = score, epoch, 0
            best_state = copy.deepcopy(model.state_dict())
        else:
            wait += 1
            if wait >= patience:
                stopped = epoch
                break

    model.load_state_dict(best_state)
    model.eval()
    with torch.inference_mode():
        probs = model(torch.from_numpy(X_test)).squeeze(1).numpy()
    return {"key": key, "losses": losses, "accs": accs, "vals": vals,
            "best_epoch": best_epoch, "best_score": best_score,
            "stopped": stopped, "probs": probs}


# -------------------------------------------------------------------- UI
st.title("Fraud detection: every step of the project")
st.caption("IEEE-CIS Fraud Detection dataset, data treatment then a neural network")

st.sidebar.header("Settings")
path = "data/train_transaction.csv"
nrows = st.sidebar.selectbox("Rows to use", [20_000, 50_000, 100_000, 200_000],
                             index=1, format_func=lambda n: f"{n:,}")
st.sidebar.write("More rows = closer to full-dataset behavior, but slower.")
st.sidebar.caption("Dataset is downloaded from Kaggle on first use; it is not stored in GitHub.")

try:
    path = ensure_dataset()
except Exception as e:
    st.error(f"Could not retrieve the dataset from Kaggle: {e}")
    st.info(
        "Make sure the Kaggle competition is accessible to your account, "
        "you have accepted its rules, and KAGGLE_API_TOKEN is set in Streamlit Secrets."
    )
    st.stop()

info, X_train, y_train, X_test, y_test = run_pipeline(path, nrows)
run_key = (path, nrows)

tabs = st.tabs(["1 Load", "2 Explore", "3 Split", "4 Outliers", "5 Missing values",
                "6 Duplicates", "7 Encoding", "8 Scaling", "9 Model", "10 Results"])

# 1 ---------------------------------------------------------------- load
with tabs[0]:
    d = info["load"]
    st.header("1. Load the data")
    c1, c2, c3 = st.columns(3)
    c1.metric("Rows", f"{d['shape'][0]:,}")
    c2.metric("Columns", d["shape"][1])
    c3.metric("Fraud rate", f"{d['fraud_rate']:.2%}")
    st.write(f"Memory: {d['mem_before']:.0f} MB, then {d['mem_after']:.0f} MB after "
             "converting float64 to float32 and int64 to int32.")
    st.dataframe(d["head"])
    st.info("Why: the file is large, so smaller number types keep it from running out of memory.")

# 2 ------------------------------------------------------------ explore
with tabs[1]:
    d = info["explore"]
    st.header("2. Explore the data")
    c1, c2, c3 = st.columns(3)
    c1.metric("Numeric columns", d["n_num"])
    c2.metric("Categorical columns", d["n_cat"])
    c3.metric("Columns over 50% missing", d["n_over_50"])
    st.write("Categorical columns:", ", ".join(d["cat_cols"]))
    st.write("Columns with the most missing values (%)")
    st.bar_chart(d["top_missing"])
    st.write("TransactionAmt")
    st.dataframe(d["amt"].to_frame("TransactionAmt"))
    st.info("Why: fraud is rare, so accuracy would be misleading. Many columns are mostly empty "
            "and the amounts are very skewed, which shapes the next steps.")

# 3 -------------------------------------------------------------- split
with tabs[2]:
    d = info["split"]
    st.header("3. Split into train and test")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Train rows", f"{d['n_train']:,}")
    c2.metric("Test rows", f"{d['n_test']:,}")
    c3.metric("Fraud rate (train)", f"{d['fraud_train']:.2%}")
    c4.metric("Fraud rate (test)", f"{d['fraud_test']:.2%}")
    st.info("Why: the split comes first, so every statistic used later (clipping bounds, fill "
            "values, scaling) is computed on train only. The test set stays unseen, with no leakage.")

# 4 ----------------------------------------------------------- outliers
with tabs[3]:
    d = info["outliers"]
    st.header("4. Outliers (IQR clipping)")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Columns checked", d["n_checked"])
    c2.metric("Columns clipped", d["n_clipped"])
    c3.metric("Skipped (IQR = 0)", d["n_skipped"])
    c4.metric("Cells clipped", f"{d['clipped_share']:.2f}%")
    a, b = st.columns(2)
    a.write("TransactionAmt before")
    a.dataframe(d["amt_before"].to_frame("before"))
    b.write("TransactionAmt after")
    b.dataframe(d["amt_after"].to_frame("after"))
    st.info("Why: values beyond Q1 - 1.5 x IQR or Q3 + 1.5 x IQR are capped, using train bounds. "
            "Columns with IQR = 0 are skipped, because clipping would turn them into a constant "
            "and erase the fraud rows.")

# 5 ---------------------------------------------------- missing values
with tabs[4]:
    d = info["missing"]
    st.header("5. Missing values")
    c1, c2 = st.columns(2)
    c1.metric("Missing cells before (train)", f"{d['na_before']:,}")
    c2.metric("Missing cells after (train + test)", f"{d['na_after']:,}")
    c1, c2, c3 = st.columns(3)
    c1.metric("Filled with the median", d["n_median"])
    c2.metric("Filled with the mean", d["n_mean"])
    c3.metric("Filled with the mode", d["n_mode"])
    st.info("Why: skewed numeric columns (|skewness| > 1) use the median, which outliers don't pull. "
            "The others use the mean, and categorical columns use the most frequent value. "
            "All values come from train and are applied to both sets.")

# 6 ------------------------------------------------------- duplicates
with tabs[5]:
    d = info["duplicates"]
    st.header("6. Duplicated values")
    c1, c2 = st.columns(2)
    c1.metric("Duplicate TransactionID (train)", d["train"])
    c2.metric("Duplicate TransactionID (test)", d["test"])
    st.info("Why: a repeated TransactionID is a real duplicate and is removed. Rows that only "
            "look alike are separate transactions and are kept, because repeated charges can be "
            "a fraud signal.")

# 7 --------------------------------------------------------- encoding
with tabs[6]:
    d = info["encoding"]
    st.header("7. Encoding the categorical variables")
    c1, c2 = st.columns(2)
    c1.metric("Shape before", f"{d['shape_before'][0]:,} x {d['shape_before'][1]}")
    c2.metric("Shape after", f"{d['shape_after'][0]:,} x {d['shape_after'][1]}")
    st.write("Encoded columns:", ", ".join(d["cat_cols"]))
    st.write("Email domains kept (the rest become 'other'):", ", ".join(map(str, d["top_domains"])))
    st.info("Why: one-hot encoding, because the categories have no natural order. Rare email "
            "domains are grouped as 'other' to avoid hundreds of nearly empty columns, and test is "
            "aligned to the train columns.")

# 8 ----------------------------------------------------------- scaling
with tabs[7]:
    d = info["scaling"]
    st.header("8. Scaling (Z-score) and final features")
    c1, c2, c3 = st.columns(3)
    c1.metric("Columns scaled", d["n_scaled"])
    c2.metric("Constant columns removed", d["n_const"])
    c3.metric("Features for the network", d["n_features"])
    fig, ax = plt.subplots(1, 2, figsize=(10, 3))
    ax[0].hist(d["amt_raw"], bins=30)
    ax[0].set_title("TransactionAmt (after clipping)")
    ax[1].hist(d["amt_scaled"], bins=30)
    ax[1].set_title("TransactionAmt (Z-score)")
    st.pyplot(fig)
    plt.close(fig)
    st.info("Why: a neural network needs inputs on the same scale. The shape stays the same, "
            "only the scale changes. Values are capped at 5 standard deviations, and constant "
            "columns are removed because they carry no information.")

# 9 -------------------------------------------------------------- model
with tabs[8]:
    st.header("9. Build and train the neural network")
    n_features = X_train.shape[1]
    st.code(str(FraudModel(n_features)))
    c1, c2, c3, c4 = st.columns(4)
    max_epochs = int(c1.number_input("Max epochs", 5, 200, 30))
    patience = int(c2.number_input("Early stopping patience", 1, 30, 8))
    batch_size = int(c3.selectbox("Batch size", [1024, 3000], index=1))
    lr = float(c4.selectbox("Learning rate", [0.01, 0.001, 0.0005], index=1))

    if st.button("Train the model"):
        bar = st.progress(0.0)
        log = st.empty()
        st.session_state["trained"] = train_model(
            X_train, y_train, X_test, run_key, max_epochs, patience, batch_size, lr, bar, log)

    t = st.session_state.get("trained")
    if t and t["key"] == run_key:
        st.success(f"Stopped at epoch {t['stopped']}. Best epoch: {t['best_epoch']} "
                   f"(validation PR-AUC {t['best_score']:.4f}). Best weights restored.")
        a, b = st.columns(2)
        a.write("Training loss")
        a.line_chart(pd.DataFrame({"loss": t["losses"]}))
        b.write("Validation PR-AUC")
        b.line_chart(pd.DataFrame({"PR-AUC": t["vals"]}))
    st.info("Why: two hidden layers with BatchNorm, Dropout and ReLU, a sigmoid output, and "
            "the Adam optimizer on mini-batches. The loss gives fraud rows a larger weight "
            "because only a few percent of rows are fraud. Early stopping watches the "
            "validation PR-AUC and keeps the best epoch.")

# 10 ------------------------------------------------------------ results
with tabs[9]:
    st.header("10. Results on the test set")
    t = st.session_state.get("trained")
    if not t or t["key"] != run_key:
        st.info("Train the model in step 9 first.")
    else:
        probs = t["probs"]
        y = y_test
        base = float(y.mean())
        c1, c2, c3 = st.columns(3)
        c1.metric("ROC-AUC", f"{roc_auc_score(y, probs):.3f}", help="0.5 = random guessing")
        c2.metric("PR-AUC", f"{average_precision_score(y, probs):.3f}",
                  help=f"A random model scores about {base:.3f} (the fraud rate)")
        c3.metric("Fraud rate (random baseline)", f"{base:.3f}")

        threshold = st.slider("Decision threshold", 0.05, 0.95, 0.70, 0.05)
        pred = (probs > threshold).astype(int)
        c1, c2, c3 = st.columns(3)
        c1.metric("Precision", f"{precision_score(y, pred, zero_division=0):.3f}")
        c2.metric("Recall", f"{recall_score(y, pred, zero_division=0):.3f}")
        c3.metric("Transactions flagged", f"{int(pred.sum()):,}")

        cm = confusion_matrix(y, pred, labels=[0, 1])
        st.write("Confusion matrix")
        st.dataframe(pd.DataFrame(cm, index=["Actual legit", "Actual fraud"],
                                  columns=["Predicted legit", "Predicted fraud"]))
        st.caption("Lower threshold = catches more fraud but more false alarms.")

        st.subheader("Check one transaction")
        only_fraud = st.checkbox("Pick only among real frauds")
        if st.button("Pick a random transaction"):
            pool = np.where(y == 1)[0] if only_fraud else np.arange(len(y))
            st.session_state["i"] = int(np.random.choice(pool))
        if "i" in st.session_state and st.session_state["i"] < len(y):
            i = st.session_state["i"]
            p = float(probs[i])
            st.write(f"Transaction #{i}: fraud probability {p:.1%}")
            st.progress(min(max(p, 0.0), 1.0))
            if p > threshold:
                st.error("Flagged as FRAUD")
            else:
                st.success("Looks LEGIT")
            st.write("Actual label:", "fraud" if y[i] == 1 else "legit")
