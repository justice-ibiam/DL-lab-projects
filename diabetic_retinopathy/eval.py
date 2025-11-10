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




def load_model(cfg, model_name, checkpoint_path, device):
    model = get_model(cfg, model_name)
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["model_state"])
    model.to(device)
    model.eval()
    print(f"✅ Loaded {model_name} from {checkpoint_path}")
    return model

def weighted_ensemble_predict(models, x, weights):
    preds = []
    for i, model in enumerate(models):
        y_pred = model(x)
        preds.append(weights[i] * y_pred)
    total_weight = sum(weights)
    return torch.sum(torch.stack(preds), dim=0) / total_weight

@torch.no_grad()
def evaluate_model(model, eval_loader, device):
    mae_sum, mse_sum, count = 0, 0, 0
    correct, within_1 = 0, 0

    for x, y in eval_loader:
        x, y = x.to(device), y.float().to(device)
        preds = model(x).squeeze(1)
        mae_sum += torch.sum(torch.abs(preds - y)).item()
        mse_sum += torch.sum((preds - y) ** 2).item()
        count += y.size(0)

        preds_rounded = torch.round(preds).clamp(0, 4)
        correct += torch.sum(preds_rounded == y).item()
        within_1 += torch.sum(torch.abs(preds_rounded - y) <= 1).item()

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

    # Evaluate individual models
    print("\n=== Individual Model Evaluation ===")
    individual_results = {}
    for i, model in enumerate(models):
        mae, mse, acc, within1 = evaluate_model(model, eval_loader, device)
        individual_results[model_names[i]] = {"MAE": mae, "MSE": mse, "Acc": acc, "Within1": within1}
        print(f"{model_names[i]} — MAE: {mae:.4f}, MSE: {mse:.4f}, Accuracy: {acc:.2f}%, Within-1 Acc: {within1:.2f}%")

    # Evaluate weighted ensemble
    mae_sum, mse_sum, count = 0, 0, 0
    correct, within_1 = 0, 0
    for x, y in eval_loader:
        x, y = x.to(device), y.float().to(device)
        preds = weighted_ensemble_predict(models, x, weights_tensor).squeeze(1)
        mae_sum += torch.sum(torch.abs(preds - y)).item()
        mse_sum += torch.sum((preds - y) ** 2).item()
        count += y.size(0)

        preds_rounded = torch.round(preds).clamp(0, 4)
        correct += torch.sum(preds_rounded == y).item()
        within_1 += torch.sum(torch.abs(preds_rounded - y) <= 1).item()

    mae = mae_sum / count
    mse = mse_sum / count
    acc = correct / count * 100
    within1_acc = within_1 / count * 100

    print("\n=== Weighted Ensemble Evaluation ===")
    print(f"MAE: {mae:.4f}, MSE: {mse:.4f}, Accuracy: {acc:.2f}%, Within-1 Accuracy: {within1_acc:.2f}%")

    # Compare ensemble vs best individual
    best_model_name = max(individual_results, key=lambda k: individual_results[k]["Within1"])
    best_within1 = individual_results[best_model_name]["Within1"]
    print(f"\nBest individual model: {best_model_name} — Within-1 Accuracy: {best_within1:.2f}%")
    improvement = within1_acc - best_within1
    print(f"Ensemble improvement over best individual: {improvement:.2f}%")

@hydra.main(version_base=None, config_path='config', config_name='default.yaml')
def main(cfg):
    checkpoints = {
        "resnet50": "checkpoints/ckpt_resnet50_mse_final_epoch5.pt",
        "densenet121": "checkpoints/ckpt_densenet121_mse_final_epoch5.pt",
        "efficientnet_b0": "checkpoints/ckpt_efficientnet_b0_mse_final_epoch5.pt",
    }

    weights = {
        "resnet50": 0.8,
        "densenet121": 1.0,
        "efficientnet_b0": 1.2,
    }

    evaluate_weighted_ensemble(cfg, checkpoints, weights)

if __name__ == "__main__":
    main()
