import torch
import torch.nn as nn


class Evaluator:
    def __init__(self, cfg, eval_loader, model, device):
        self.cfg = cfg
        self.eval_loader = eval_loader
        self.model = model
        self.device = device
        self.criterion = nn.BCEWithLogitsLoss()

    @torch.no_grad()
    
    def eval(self):
        self.model.eval()
        total_loss = 0.0
        correct = 0
        total = 0

        for step, (x, y_true) in enumerate(self.eval_loader):
            x = x.to(self.device)
            y_true = y_true.to(self.device)

            # Forward pass
            y_pred = self.model(x)          # z.B. [B, 1] oder [B]
            y_pred = y_pred.view(-1)        # [B]

            # Targets für Loss: float [0,1], Shape [B]
            y_true_float = y_true.float().view(-1)
  
            # Compute loss
            loss = self.criterion(y_pred, y_true_float)
            total_loss += loss.item()

            # Compute accuracy
            probs = torch.sigmoid(y_pred)   # [B]
            preds = (probs > 0.5).long()    # [B]

            y_true_long = y_true.view(-1).long()   # [B]
            correct += (preds == y_true_long).sum().item()
            total += y_true_long.size(0)

        avg_loss = total_loss / len(self.eval_loader)
        accuracy = correct / total

        print(f"[Validation] Loss: {avg_loss:.4f}, Accuracy: {accuracy*100:.2f}%")

        return avg_loss, accuracy