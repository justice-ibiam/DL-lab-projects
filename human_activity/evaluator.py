import torch
import torch.nn as nn


class Evaluator:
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
        total_acc = 0.0
        total_samples = 0

        # confusion matrix components
        TP = TN = FP = FN = 0

        for x, y_true in self.eval_loader:
            x = x.to(self.device)

            y_true = 0  #TODO: define y_true

            logits = self.model(x).view(-1)

            # BCE loss
            loss = self.criterion(logits, y_true)

            # prediction
            probs = torch.sigmoid(logits)
            preds = (probs > 0.5).float() #TODO this is wrong, but idk how it would look like for seq2seq

            # accuracy
            acc = (preds == y_true).float().mean().item()

            # confusion matrix (maybe not for so many labels)

            batch_size = y_true.size(0)
            total_samples += batch_size
            total_loss += loss.item() * batch_size
            total_acc += acc * batch_size

        # final metrics
        avg_loss = total_loss / total_samples
        avg_acc = total_acc / total_samples

        print(f"\nValidation:")
        print(f"  Loss:      {avg_loss:.4f}")
        print(f"  Accuracy:  {avg_acc:.4f}")

        return {
            "val_loss": avg_loss,
            "val_accuracy": avg_acc,
        }