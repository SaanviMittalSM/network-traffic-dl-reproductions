"""Small helper to run every trained method over one test split and collect metrics.
Kept out of run.py just to keep that file's control flow readable."""
import torch

from baselines import predict_1nn, predict_xgboost
from evaluate import classification_metrics


@torch.no_grad()
def _probe_predict(traffic_encoder, head, loader, device):
    traffic_encoder.eval()
    head.eval()
    y_true, y_pred = [], []
    for batch in loader:
        pooled = traffic_encoder.encode(batch["features"].to(device), batch["padding_mask"].to(device))
        logits = head(pooled)
        y_pred.append(logits.argmax(dim=-1).cpu().numpy())
        y_true.append(batch["label"].numpy())
    import numpy as np
    return np.concatenate(y_true), np.concatenate(y_pred)


@torch.no_grad()
def _model_predict(model, loader, device):
    model.eval()
    y_true, y_pred = [], []
    for batch in loader:
        logits = model(batch["features"].to(device), batch["padding_mask"].to(device))
        y_pred.append(logits.argmax(dim=-1).cpu().numpy())
        y_true.append(batch["label"].numpy())
    import numpy as np
    return np.concatenate(y_true), np.concatenate(y_pred)


def evaluate_all_methods(traffic_encoder, linear_head, mlp_head, supervised_model,
                          nn_clf, nn_mean, nn_std, xgb_clf, test_loader, test_ds, device):
    results = {}

    y_true, y_pred = _probe_predict(traffic_encoder, linear_head, test_loader, device)
    results["FlowCLIP + Linear Head"] = classification_metrics(y_true, y_pred)

    y_true, y_pred = _probe_predict(traffic_encoder, mlp_head, test_loader, device)
    results["FlowCLIP + MLP Head"] = classification_metrics(y_true, y_pred)

    y_true, y_pred = _model_predict(supervised_model, test_loader, device)
    results["Supervised Transformer"] = classification_metrics(y_true, y_pred)

    y_pred = predict_1nn(nn_clf, nn_mean, nn_std, test_ds.features)
    results["1-NN"] = classification_metrics(test_ds.labels, y_pred)

    y_pred = predict_xgboost(xgb_clf, test_ds.features)
    results["XGBoost"] = classification_metrics(test_ds.labels, y_pred)

    return results
