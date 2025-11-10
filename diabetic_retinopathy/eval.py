import hydra
import torch

from datasets import get_dataset
from models import get_model
from evaluator import Evaluator
import numpy
import os

import torch
import torch.nn as nn
from omegaconf import OmegaConf
# from diabetic_retinopathy.data import get_dataset
# from diabetic_retinopathy.models import get_model





def find_best_checkpoint(checkpoint_dir, ckpt_prefix):
    """Finds the lowest-val-MAE checkpoint for a given model prefix."""
    ckpts = [f for f in os.listdir(checkpoint_dir) if f.startswith(f"ckpt_{ckpt_prefix}")]
    if not ckpts:
        raise FileNotFoundError(f"No checkpoints found for {ckpt_prefix} in {checkpoint_dir}")

    # prioritize 'best' if it exists, otherwise pick the latest
    for ck in ckpts:
        if "best" in ck:
            return os.path.join(checkpoint_dir, ck)
    # fallback to last stage
    return os.path.join(checkpoint_dir, sorted(ckpts)[-1])


def load_model(cfg, model_name, checkpoint_path, device):
    model = get_model(cfg, model_name)
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["model_state"])
    model.to(device)
    model.eval()
    print(f"✅ Loaded {model_name} from {checkpoint_path}")
    return model


# ======== PREDICTION HELPERS ========

def weighted_ensemble_predict(models, x, weights):
    preds = []
    for i, model in enumerate(models):
        y_pred = model(x)
        preds.append(weights[i] * y_pred)
    total_weight = sum(weights)
    return torch.sum(torch.stack(preds), dim=0) / total_weight


# ======== EVALUATION ========

@torch.no_grad()
def evaluate_single_model(cfg, model, eval_loader, device):
    mse_loss = nn.MSELoss()
    mae_sum, mse_sum, correct, within_1, count = 0, 0, 0, 0, 0

    for x, y in eval_loader:
        x, y = x.to(device), y.float().to(device)
        preds = model(x).squeeze(1)

        mae_sum += torch.sum(torch.abs(preds - y)).item()
        mse_sum += torch.sum((preds - y) ** 2).item()

        preds_rounded = torch.round(preds).clamp(0, 4)
        correct += torch.sum(preds_rounded == y).item()
        within_1 += torch.sum(torch.abs(preds_rounded - y) <= 1).item()
        count += y.size(0)

    mae = mae_sum / count
    mse = mse_sum / count
    acc = correct / count * 100
    within1_acc = within_1 / count * 100
    return mae, mse, acc, within1_acc


@torch.no_grad()
def evaluate_weighted_ensemble(cfg, checkpoints, weights):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    _, eval_loader = get_dataset(cfg, split="eval")

    model_names = list(checkpoints.keys())
    models = [
        load_model(cfg, name, checkpoints[name], device)
        for name in model_names
    ]

    weights_tensor = torch.tensor([weights[name] for name in model_names], device=device)

    # Evaluate each model individually first
    print("\n=== Individual Model Evaluation ===")
    for name, model in zip(model_names, models):
        mae, mse, acc, within1_acc = evaluate_single_model(cfg, model, eval_loader, device)
        print(f"\n{name} — MAE: {mae:.4f}, MSE: {mse:.4f}, Accuracy: {acc:.2f}%, Within-1 Accuracy: {within1_acc:.2f}%")

    # Now ensemble
    print("\n=== Weighted Ensemble Evaluation ===")
    mae_sum, mse_sum, correct, within_1, count = 0, 0, 0, 0, 0

    for x, y in eval_loader:
        x, y = x.to(device), y.float().to(device)
        preds = weighted_ensemble_predict(models, x, weights_tensor).squeeze(1)
        mae_sum += torch.sum(torch.abs(preds - y)).item()
        mse_sum += torch.sum((preds - y) ** 2).item()

        preds_rounded = torch.round(preds).clamp(0, 4)
        correct += torch.sum(preds_rounded == y).item()
        within_1 += torch.sum(torch.abs(preds_rounded - y) <= 1).item()
        count += y.size(0)

    mae = mae_sum / count
    mse = mse_sum / count
    acc = correct / count * 100
    within1_acc = within_1 / count * 100

    print(f"\nWeighted Ensemble — MAE: {mae:.4f}, MSE: {mse:.4f}")
    print(f"Accuracy: {acc:.2f}%, Within-1 Accuracy: {within1_acc:.2f}%")


# ======== MAIN ENTRY ========

@hydra.main(version_base=None, config_path="config", config_name="default.yaml")
def main(cfg):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt_dir = cfg.checkpoint_dir

    # Automatically select the best checkpoints
    checkpoints = {
        "resnet50": find_best_checkpoint(ckpt_dir, "resnet50_mse"),
        "densenet121": find_best_checkpoint(ckpt_dir, "densenet121_mse"),
        "efficientnet_b0": find_best_checkpoint(ckpt_dir, "efficientnet_b0_mse"),
    }

    # Weight assignment (based on prior MAE ranking, can be tuned)
    weights = {
        "resnet50": 1.0,
        "densenet121": 1.0,
        "efficientnet_b0": 1.0,
    }

    evaluate_weighted_ensemble(cfg, checkpoints, weights)


if __name__ == "__main__":
    main()
