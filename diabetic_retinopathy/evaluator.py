import torch
import torch.nn as nn
from torch.cuda.amp import autocast


class Evaluator:
    def __init__(self, cfg, eval_loader, model, device):
        self.cfg = cfg
        self.eval_loader = eval_loader
        self.model = model
        self.device = device
        self.criterion = nn.BCEWithLogitsLoss()
        self.train_mode = cfg.train_mode
        self.model_name = cfg.model.name
        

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
            # print(f"model: {self.model_name}  mode: {self.train_mode}")

            # convert 0–4 → binary 0/1
            # y_true = (y_true > 0).float().view(-1).to(self.device)

            if self.model_name == 'vit' and self.train_mode == 'finetune':
                    y_true = (y_true > 0).float().unsqueeze(1).to(self.device)
                    logits = self.model.forward_classifier(x)
                    loss = self.criterion(logits, y_true)
            else:
                y_true = (y_true > 0).float().view(-1).to(self.device)
                logits = self.model(x).view(-1)

                # BCE loss
                loss = self.criterion(logits, y_true)

            # prediction
            probs = torch.sigmoid(logits)
            preds = (probs > 0.5).float()

            # accuracy
            acc = (preds == y_true).float().mean().item()

            # confusion matrix
            TP += ((preds == 1) & (y_true == 1)).sum().item()
            TN += ((preds == 0) & (y_true == 0)).sum().item()
            FP += ((preds == 1) & (y_true == 0)).sum().item()
            FN += ((preds == 0) & (y_true == 1)).sum().item()

            batch_size = y_true.size(0)
            total_samples += batch_size
            total_loss += loss.item() * batch_size
            total_acc += acc * batch_size

        # final metrics
        avg_loss = total_loss / total_samples
        avg_acc = total_acc / total_samples

        precision = TP / (TP + FP + 1e-8)
        recall = TP / (TP + FN + 1e-8)
        f1 = 2 * precision * recall / (precision + recall + 1e-8)

        print(f"\nValidation:")
        print(f"  Loss:      {avg_loss:.4f}")
        print(f"  Accuracy:  {avg_acc:.4f}")
        print(f"  Precision: {precision:.4f}")
        print(f"  Recall:    {recall:.4f}")
        print(f"  F1-score:  {f1:.4f}")
        print(f"  Confusion Matrix:")
        print(f"    TP={TP}  FP={FP}")
        print(f"    FN={FN}  TN={TN}\n")

        return {
            "val_loss": avg_loss,
            "val_accuracy": avg_acc,
            "val_precision": precision,
            "val_recall": recall,
            "val_f1": f1,
            "TP": TP, "FP": FP, "TN": TN, "FN": FN
        }