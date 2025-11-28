import torch
import torch.nn as nn
import wandb


class MultiClassEvaluator:
    def __init__(self, cfg, eval_loader, model, device):
        self.cfg = cfg
        self.eval_loader = eval_loader
        self.model = model
        self.device = device
        self.criterion = nn.CrossEntropyLoss()

    @torch.no_grad()
    
    def eval(self):
        self.model.eval()
        total_loss = 0.0
        correct = 0
        total = 0
        tp = 0
        tn = 0
        fp = 0
        fn = 0

        for step, (x, y_true) in enumerate(self.eval_loader):
            x = x.to(self.device)
            y_true = y_true.to(self.device)

            # Forward pass
            y_pred = self.model(x)         
  
            # Compute loss
            loss = self.criterion(y_pred, y_true)
            total_loss += loss.item()

            # Compute accuracy
            preds = torch.argmax(y_pred, dim=1) 
            correct += (preds == y_true).sum().item()

            total += y_true.size(0)


        accuracy = correct / total
        avg_loss = total_loss / len(self.eval_loader)
        wandb.log({
            "eval/loss": avg_loss,
            "eval/accuracy": accuracy
            })
        print(f"[Validation] Loss: {avg_loss:.4f}, Accuracy: {accuracy*100:.2f}%")

        return avg_loss, accuracy