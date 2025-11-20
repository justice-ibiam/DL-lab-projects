import torch
import torch.nn as nn
#import wandb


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
        tp = 0
        tn = 0
        fp = 0
        fn = 0

        for step, (x, y_true) in enumerate(self.eval_loader):
            x = x.to(self.device)
            y_true = y_true.to(self.device)

            # Forward pass
            y_pred = self.model(x)         
            y_pred = y_pred.view(-1)        # [B]

            y_true_float = y_true.float().view(-1)
  
            # Compute loss
            loss = self.criterion(y_pred, y_true_float)
            total_loss += loss.item()

            # Compute accuracy
            probs = torch.sigmoid(y_pred)   # [B]
            preds = (probs > 0.5).long()    # [B]

            y_true_long = y_true.view(-1).long()   # [B]
            correct += (preds == y_true_long).sum().item()
            tp += ((preds == y_true_long) & (y_true_long == 1)).sum().item()
            tn += ((preds == y_true_long) & (y_true_long == 0)).sum().item()
            fn += ((preds != y_true_long) & (y_true_long == 1)).sum().item()
            fp += ((preds != y_true_long) & (y_true_long == 0)).sum().item()

            total += y_true_long.size(0)


        accuracy = correct / total
        avg_loss = total_loss / len(self.eval_loader)
 #       wandb.log({
  #          "eval/loss": avg_loss,
   #         "eval/accuracy": accuracy
    #        })
        print(f"[Validation] Loss: {avg_loss:.4f}, Accuracy: {accuracy*100:.2f}%")
        print(f"TP: {tp}, FP: {fp}")
        print(f"FN: {fn}, TN: {tn}")

        return avg_loss, accuracy