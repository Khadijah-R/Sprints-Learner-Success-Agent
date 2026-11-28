"""
Sprints Learner Success & Support Agent
Standalone training script for Sprint 2 (Week 2 MLP) and Sprint 3 (five-week LSTM).

Usage:
    python train_pytorch.py --data ../data/learners_cleaned.csv

Dependencies:
    pandas, numpy, scikit-learn, joblib, torch, matplotlib

This script reproduces the notebook experiments. With only 25 learners, results
are exploratory and must not be treated as production validation.
"""
from __future__ import annotations

import argparse
import copy
import random
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset, Dataset
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def load_data(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Dataset not found: {path}")
    df = pd.read_csv(path)
    required = {
        "learner_id", "cohort_city", "week_1_quiz", "week_2_quiz",
        "week_3_quiz", "week_4_quiz", "week_5_quiz", "dropped_out"
    }
    missing = sorted(required - set(df.columns))
    if missing:
        raise ValueError(f"Dataset is missing required columns: {missing}")
    return df


class DropoutRiskMLP(nn.Module):
    """Sprint 2 feed-forward model."""
    def __init__(self, input_dim: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 16),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(16, 8),
            nn.ReLU(),
            nn.Linear(8, 1),
        )

    def forward(self, x):
        return self.net(x)


def train_mlp(df: pd.DataFrame, output_dir: Path) -> None:
    """Train the Week 2 model without using later-week or project information."""
    required = ["cohort_city", "week_1_quiz", "week_2_quiz", "dropped_out"]
    data = df[["learner_id"] + required].copy()
    data["week1_missing"] = data["week_1_quiz"].isna().astype(int)
    data["week2_missing"] = data["week_2_quiz"].isna().astype(int)
    data["week1_to_week2_change"] = data["week_2_quiz"] - data["week_1_quiz"]

    features = [
        "cohort_city", "week_1_quiz", "week_2_quiz",
        "week1_to_week2_change", "week1_missing", "week2_missing"
    ]
    X = data[features]
    y = data["dropped_out"].astype(int)

    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y, test_size=0.40, random_state=SEED, stratify=y
    )
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=0.50, random_state=SEED, stratify=y_temp
    )

    numeric = [
        "week_1_quiz", "week_2_quiz", "week1_to_week2_change",
        "week1_missing", "week2_missing"
    ]
    categorical = ["cohort_city"]

    num_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    cat_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])
    preprocessor = ColumnTransformer([
        ("num", num_pipe, numeric),
        ("cat", cat_pipe, categorical),
    ])

    X_train_p = preprocessor.fit_transform(X_train)
    X_val_p = preprocessor.transform(X_val)
    X_test_p = preprocessor.transform(X_test)

    model = DropoutRiskMLP(X_train_p.shape[1]).to(DEVICE)

    def make_loader(features_array, labels, shuffle=False):
        xt = torch.tensor(np.asarray(features_array), dtype=torch.float32)
        yt = torch.tensor(np.asarray(labels), dtype=torch.float32).reshape(-1, 1)
        return DataLoader(TensorDataset(xt, yt), batch_size=8, shuffle=shuffle)

    train_loader = make_loader(X_train_p, y_train, True)
    val_loader = make_loader(X_val_p, y_val, False)

    positives = int((y_train == 1).sum())
    negatives = int((y_train == 0).sum())
    pos_weight = torch.tensor(
        [negatives / max(positives, 1)], dtype=torch.float32, device=DEVICE
    )
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01, weight_decay=0.01)

    def validation_loss():
        model.eval()
        losses = []
        with torch.no_grad():
            for xb, yb in val_loader:
                losses.append(loss_fn(model(xb.to(DEVICE)), yb.to(DEVICE)).item())
        return float(np.mean(losses))

    best_loss = float("inf")
    best_weights = None
    patience_count = 0
    for epoch in range(300):
        model.train()
        losses = []
        for xb, yb in train_loader:
            xb, yb = xb.to(DEVICE), yb.to(DEVICE)
            optimizer.zero_grad()
            loss = loss_fn(model(xb), yb)
            loss.backward()
            optimizer.step()
            losses.append(loss.item())

        val_loss = validation_loss()
        if val_loss < best_loss:
            best_loss = val_loss
            best_weights = {
                key: value.detach().cpu().clone()
                for key, value in model.state_dict().items()
            }
            patience_count = 0
        else:
            patience_count += 1
        if patience_count >= 25:
            print(f"MLP early stopping at epoch {epoch + 1}")
            break

    if best_weights is None:
        raise RuntimeError("MLP training did not produce a checkpoint.")
    model.load_state_dict(best_weights)

    def probabilities(features_array):
        model.eval()
        xt = torch.tensor(np.asarray(features_array), dtype=torch.float32, device=DEVICE)
        with torch.no_grad():
            logits = model(xt).cpu().numpy().ravel()
        return 1.0 / (1.0 + np.exp(-logits))

    val_prob = probabilities(X_val_p)
    threshold_rows = []
    for threshold in np.arange(0.10, 0.91, 0.05):
        pred = (val_prob >= threshold).astype(int)
        threshold_rows.append({
            "threshold": round(float(threshold), 2),
            "precision": precision_score(y_val, pred, zero_division=0),
            "recall": recall_score(y_val, pred, zero_division=0),
            "f1": f1_score(y_val, pred, zero_division=0),
        })
    threshold_table = pd.DataFrame(threshold_rows)
    selected_threshold = float(
        threshold_table.sort_values(["f1", "recall"], ascending=False)
        .iloc[0]["threshold"]
    )

    test_prob = probabilities(X_test_p)
    test_pred = (test_prob >= selected_threshold).astype(int)
    metrics = {
        "accuracy": accuracy_score(y_test, test_pred),
        "precision": precision_score(y_test, test_pred, zero_division=0),
        "recall": recall_score(y_test, test_pred, zero_division=0),
        "f1": f1_score(y_test, test_pred, zero_division=0),
    }

    output_dir.mkdir(parents=True, exist_ok=True)
    torch.save({
        "model_state_dict": model.state_dict(),
        "input_dim": X_train_p.shape[1],
        "threshold": selected_threshold,
        "features": features,
        "prediction_cutoff": "end_of_week_2",
    }, output_dir / "dropout_risk_mlp.pt")
    joblib.dump(preprocessor, output_dir / "week2_preprocessor.joblib")

    test_detail = pd.DataFrame({
        "learner_id": data.loc[X_test.index, "learner_id"].values,
        "actual_dropout": y_test.values,
        "predicted_probability": np.round(test_prob, 3),
        "predicted_dropout": test_pred,
    })
    test_detail.to_csv(output_dir / "mlp_test_predictions.csv", index=False)
    threshold_table.to_csv(output_dir / "mlp_validation_thresholds.csv", index=False)

    print("\nSprint 2 — Week 2 MLP")
    print(f"Split sizes: train={len(X_train)}, validation={len(X_val)}, test={len(X_test)}")
    print(f"Selected validation threshold: {selected_threshold:.2f}")
    print("Held-out test metrics:", {k: round(float(v), 3) for k, v in metrics.items()})
    print("Saved MLP checkpoint and preprocessor to:", output_dir)


class SequenceDataset(Dataset):
    def __init__(self, X, y):
        self.X = torch.tensor(X, dtype=torch.float32)
        self.y = torch.tensor(y, dtype=torch.float32)

    def __len__(self):
        return len(self.y)

    def __getitem__(self, index):
        return self.X[index], self.y[index]


class LearnerLSTM(nn.Module):
    """Sprint 3 five-week sequence model."""
    def __init__(self, input_size=2, hidden_size=8):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=input_size, hidden_size=hidden_size,
            num_layers=1, batch_first=True
        )
        self.classifier = nn.Linear(hidden_size, 1)

    def forward(self, x, return_embedding=False):
        _, (hidden_state, cell_state) = self.lstm(x)
        embedding = hidden_state[-1]
        logits = self.classifier(embedding).squeeze(1)
        if return_embedding:
            return logits, embedding, cell_state[-1]
        return logits


def train_lstm(df: pd.DataFrame, output_dir: Path) -> None:
    """Train the retrospective five-week LSTM experiment."""
    week_cols = [f"week_{i}_quiz" for i in range(1, 6)]
    work = df[["learner_id", "dropped_out"] + week_cols].copy()
    work[week_cols] = work[week_cols].apply(pd.to_numeric, errors="coerce")
    work["dropped_out"] = pd.to_numeric(work["dropped_out"], errors="raise").astype(int)

    indices = np.arange(len(work))
    train_idx, temp_idx = train_test_split(
        indices, test_size=0.40, random_state=SEED,
        stratify=work["dropped_out"]
    )
    val_idx, test_idx = train_test_split(
        temp_idx, test_size=0.50, random_state=SEED,
        stratify=work.iloc[temp_idx]["dropped_out"]
    )
    train_df = work.iloc[train_idx].copy()
    val_df = work.iloc[val_idx].copy()
    test_df = work.iloc[test_idx].copy()

    train_medians = train_df[week_cols].median()
    fallback = train_df[week_cols].stack().median()
    train_medians = train_medians.fillna(fallback)

    scaler = StandardScaler()
    scaler.fit(train_df[week_cols].fillna(train_medians))

    def make_sequences(part):
        raw = part[week_cols].to_numpy(dtype=float)
        missing = np.isnan(raw).astype(np.float32)
        imputed = pd.DataFrame(raw, columns=week_cols).fillna(train_medians).to_numpy(dtype=float)
        scaled = scaler.transform(imputed).astype(np.float32)
        X = np.stack([scaled, missing], axis=-1).astype(np.float32)
        y = part["dropped_out"].to_numpy(dtype=np.float32)
        return X, y

    X_train, y_train = make_sequences(train_df)
    X_val, y_val = make_sequences(val_df)
    X_test, y_test = make_sequences(test_df)

    train_loader = DataLoader(
        SequenceDataset(X_train, y_train), batch_size=8, shuffle=True
    )
    model = LearnerLSTM(input_size=2, hidden_size=8).to(DEVICE)

    positives = max(float(y_train.sum()), 1.0)
    negatives = max(float(len(y_train) - y_train.sum()), 1.0)
    pos_weight = torch.tensor([negatives / positives], dtype=torch.float32, device=DEVICE)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01, weight_decay=1e-3)

    def evaluate_loss(X, y):
        model.eval()
        with torch.no_grad():
            xb = torch.tensor(X, dtype=torch.float32, device=DEVICE)
            yb = torch.tensor(y, dtype=torch.float32, device=DEVICE)
            return criterion(model(xb), yb).item()

    best_val = float("inf")
    best_state = None
    patience, wait = 20, 0
    for epoch in range(1, 201):
        model.train()
        batch_losses = []
        for xb, yb in train_loader:
            xb, yb = xb.to(DEVICE), yb.to(DEVICE)
            optimizer.zero_grad()
            loss = criterion(model(xb), yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            batch_losses.append(loss.item())

        val_loss = evaluate_loss(X_val, y_val)
        if val_loss < best_val:
            best_val = val_loss
            best_state = copy.deepcopy(model.state_dict())
            wait = 0
        else:
            wait += 1
        if wait >= patience:
            print(f"LSTM early stopping at epoch {epoch}")
            break

    if best_state is not None:
        model.load_state_dict(best_state)

    model.eval()
    with torch.no_grad():
        test_tensor = torch.tensor(X_test, dtype=torch.float32, device=DEVICE)
        test_prob = torch.sigmoid(model(test_tensor)).cpu().numpy()
    test_pred = (test_prob >= 0.50).astype(int)
    test_true = y_test.astype(int)
    metrics = {
        "accuracy": accuracy_score(test_true, test_pred),
        "precision": precision_score(test_true, test_pred, zero_division=0),
        "recall": recall_score(test_true, test_pred, zero_division=0),
        "f1": f1_score(test_true, test_pred, zero_division=0),
    }

    output_dir.mkdir(parents=True, exist_ok=True)
    torch.save({
        "model_state_dict": model.state_dict(),
        "input_size": 2,
        "hidden_size": 8,
        "week_columns": week_cols,
        "train_medians": train_medians.to_dict(),
        "scaler_mean": scaler.mean_.tolist(),
        "scaler_scale": scaler.scale_.tolist(),
        "seed": SEED,
        "scope": "retrospective five-week sequence experiment",
    }, output_dir / "learner_lstm_checkpoint.pt")

    predictions = pd.DataFrame({
        "learner_id": test_df["learner_id"].to_numpy(),
        "actual_dropout": test_true,
        "predicted_probability": np.round(test_prob, 3),
        "predicted_dropout": test_pred,
    })
    predictions.to_csv(output_dir / "lstm_test_predictions.csv", index=False)
    pd.DataFrame([metrics]).to_csv(output_dir / "lstm_test_metrics.csv", index=False)

    print("\nSprint 3 — five-week LSTM (retrospective)")
    print(f"Split sizes: train={len(train_df)}, validation={len(val_df)}, test={len(test_df)}")
    print("Held-out test metrics:", {k: round(float(v), 3) for k, v in metrics.items()})
    print("Saved LSTM checkpoint and evaluation outputs to:", output_dir)


def main():
    parser = argparse.ArgumentParser(description="Train Sprint 2 MLP and Sprint 3 LSTM models.")
    parser.add_argument("--data", type=Path, default=Path("../data/learners_cleaned.csv"),
                        help="Path to learners_cleaned.csv")
    parser.add_argument("--output", type=Path, default=Path("../models"),
                        help="Base output directory for model artifacts")
    parser.add_argument("--skip-mlp", action="store_true")
    parser.add_argument("--skip-lstm", action="store_true")
    args = parser.parse_args()

    df = load_data(args.data)
    print(f"Loaded {len(df)} learner records. Device: {DEVICE}")
    if not args.skip_mlp:
        train_mlp(df, args.output / "sprint2")
    if not args.skip_lstm:
        train_lstm(df, args.output / "sprint3")


if __name__ == "__main__":
    main()
