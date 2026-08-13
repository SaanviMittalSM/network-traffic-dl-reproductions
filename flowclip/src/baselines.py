"""1-NN and XGBoost baselines (Section IV-E), matching the paper's setup: flatten the fixed-length
input sequence, z-score-normalize for 1-NN (fit on train stats), Manhattan distance."""
import numpy as np
from sklearn.neighbors import KNeighborsClassifier
from xgboost import XGBClassifier


def flatten_features(features: np.ndarray) -> np.ndarray:
    """features: (N, packet_limit, 2) -> (N, packet_limit*2), matching the paper's baseline prep."""
    return features.reshape(features.shape[0], -1)


def fit_1nn(train_features: np.ndarray, train_labels: np.ndarray):
    """1-NN with z-score normalization (fit on train) + Manhattan distance, per the paper."""
    x = flatten_features(train_features)
    mean = x.mean(axis=0)
    std = x.std(axis=0)
    std[std == 0] = 1.0
    x_norm = (x - mean) / std
    clf = KNeighborsClassifier(n_neighbors=1, metric="manhattan", n_jobs=-1)
    clf.fit(x_norm, train_labels)
    return clf, mean, std


def predict_1nn(clf, mean, std, features: np.ndarray) -> np.ndarray:
    x = flatten_features(features)
    x_norm = (x - mean) / std
    return clf.predict(x_norm)


def fit_xgboost(train_features: np.ndarray, train_labels: np.ndarray, val_features: np.ndarray,
                 val_labels: np.ndarray, n_classes: int, early_stopping_rounds: int = 10):
    """XGBoost multiclass softmax with early stopping on a validation set, per the paper."""
    x_train = flatten_features(train_features)
    x_val = flatten_features(val_features)
    clf = XGBClassifier(
        objective="multi:softmax",
        num_class=n_classes,
        early_stopping_rounds=early_stopping_rounds,
        eval_metric="mlogloss",
        n_jobs=-1,
    )
    clf.fit(x_train, train_labels, eval_set=[(x_val, val_labels)], verbose=False)
    return clf


def predict_xgboost(clf, features: np.ndarray) -> np.ndarray:
    return clf.predict(flatten_features(features))
