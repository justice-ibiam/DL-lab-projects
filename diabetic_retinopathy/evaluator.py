import torch
import torch.nn as nn
from models.resnet50.utils import predict_ordinal, coral_loss


class Evaluator:
    def __init__(self, cfg, eval_loader, model, device):
        self.cfg = cfg
        self.eval_loader = eval_loader
        self.model = model
        self.device = device
        self.criterion = coral_loss  # use ordinal loss instead of MSE

    @torch.no_grad()
    def eval(self):
        self.model.eval()  # set model to evaluation mode
        total_loss = 0.0
        total_mae = 0.0
        within1_total = 0
        total_samples = 0

        for x, y_true in self.eval_loader:
            x = x.to(self.device)
            y_true = y_true.long().to(self.device)  # integer labels 0–4

            # Forward pass
            logits = self.model(x)  # shape [B, 4] for 5-class ordinal setup

            # Compute CORAL loss
            loss = self.criterion(logits, y_true, self.device)

            # Convert logits → class predictions
            preds = predict_ordinal(logits)

            # Compute MAE between predicted class and true class
            mae = torch.mean(torch.abs(preds.float() - y_true.float()))

            batch_size = y_true.size(0)
            total_loss += loss.item() * batch_size
            total_mae += mae.item() * batch_size

            # Compute Within-1 Accuracy
            within1_total += (torch.abs(preds - y_true) <= 1).sum().item()
            total_samples += batch_size

        # Compute averages
        avg_loss = total_loss / total_samples
        avg_mae = total_mae / total_samples
        within1_acc = 100 * within1_total / total_samples

        print(f"[Validation] Loss: {avg_loss:.4f}, MAE: {avg_mae:.4f}, Within-1 Acc: {within1_acc:.2f}%")
        return {"val_loss": avg_loss, "val_mae": avg_mae, "within1_acc": within1_acc}
