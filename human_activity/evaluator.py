import torch
import torch.nn as nn


class Evaluator:
    def __init__(self, cfg, eval_loader, model, device):
        self.eval_loader = eval_loader
        self.model = model
        self.device = device
        self.criterion = torch.nn.CrossEntropyLoss()
        self.num_classes = cfg.dataset.num_classes

    @torch.no_grad()
    def eval(self):
        self.model.eval()

        total_loss = 0.0
        total_correct = 0
        total_samples = 0

        conf_mat = torch.zeros(
            self.num_classes,
            self.num_classes,
            dtype=torch.long
        )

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
            for t,p in zip(y,preds):
                conf_mat[t.long(),p.long()] += 1

        avg_loss = total_loss / len(self.eval_loader)
        accuracy = total_correct / total_samples
        # Per-class precision, recall, F1
        TP = conf_mat.diag().float()
        FP = conf_mat.sum(dim=0).float() - TP
        FN = conf_mat.sum(dim=1).float() - TP

        precision = TP / (TP + FP + 1e-8)
        recall    = TP / (TP + FN + 1e-8)
        f1        = 2 * precision * recall / (precision + recall + 1e-8)

        # Macro averages
        precision_macro = precision.mean().item()
        recall_macro    = recall.mean().item()
        f1_macro        = f1.mean().item()

        print("\nValidation:")
        print(f"  Loss:      {avg_loss:.4f}")
        print(f"  Accuracy:  {accuracy:.4f}")
        print(f"  Precision: {precision_macro:.4f}")
        print(f"  Recall:    {recall_macro:.4f}")
        print(f"  F1-score:  {f1_macro:.4f}")
        print(f"  Confusion matrix:\n{conf_mat}\n")

        return {
            "val_loss": avg_loss,
            "val_accuracy": accuracy,
            "val_precision": precision_macro,
            "val_recall": recall_macro,
            "val_f1": f1_macro,
            "confusion_matrix": conf_mat
        }

