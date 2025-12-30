import torch
import torch.nn as nn


class Evaluator:
    def __init__(self, cfg, eval_loader, model, device):
        self.eval_loader = eval_loader
        self.model = model
        self.device = device
        self.criterion = torch.nn.CrossEntropyLoss()

    @torch.no_grad()
    def eval(self):
        self.model.eval()

        total_loss = 0.0
        total_correct = 0
        total_samples = 0

        for x, y in self.eval_loader:
            x = x.to(self.device)      # (B, T, 6)
            y = y.to(self.device)      # (B, T)

            logits = self.model(x)     # (B, T, 12)

            # loss = self.criterion(
            #     logits.view(-1, logits.size(-1)),
            #     y.view(-1)
            # )
            loss = self.criterion(logits, y)

            preds = logits.argmax(dim=-1)

            total_loss += loss.item()
            total_correct += (preds == y).sum().item()
            total_samples += y.numel()

        avg_loss = total_loss / len(self.eval_loader)
        avg_acc = total_correct / total_samples

        print(f"\nValidation:")
        print(f"  Loss:     {avg_loss:.4f}")
        print(f"  Accuracy: {avg_acc:.4f}\n")
    
        return {
            "val_loss": avg_loss,
            "val_accuracy": avg_acc
        }
