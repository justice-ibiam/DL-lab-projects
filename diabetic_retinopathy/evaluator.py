import torch
import torch.nn as nn


class Evaluator:
    def __init__(self, cfg, eval_loader, model, device):
        self.cfg = cfg
        self.eval_loader = eval_loader
        self.model = model
        self.device = device
        self.criterion = nn.MSELoss()

    @torch.no_grad()
    
    def eval(self):
        self.model.eval()  # set model to evaluation mode
        total_loss = 0.0
        total_mae = 0.0
        within1_total = 0
        total_samples = 0
        binary_total = 0

        for x, y_true in self.eval_loader:
            x = x.to(self.device)

            y_true = y_true.float().to(self.device)
            y_true = y_true.view(-1)

            # Forward pass
            y_pred = self.model(x)*4.0
            y_pred = y_pred.view(-1)

            # Compute loss
            loss = self.criterion(y_pred/4.0, y_true/4.0)
            mae = torch.mean(torch.abs(y_pred - y_true))

            batch_size = y_true.size(0)
            total_loss += loss.item() * batch_size
            total_mae += mae.item() * batch_size

            # Compute accuracy
            #preds = torch.argmax(y_pred, dim=1)
            preds = torch.round(y_pred).long().clamp(0, 4) # for regression
            within1_total += (torch.abs(preds - y_true.long()) <= 0.5).sum().item()# changed to real accuracy
            binary_total += (((y_true <= 1) & (preds <= 1)) | ((y_true > 1) & (preds > 1))).sum().item()

            

            total_samples += batch_size


        # Compute averages
        avg_loss = total_loss / total_samples
        avg_mae  = total_mae / total_samples
        within1_acc = 100*within1_total /total_samples
        binary_acc = 100*binary_total /total_samples     

        print(f"[Validation] Loss: {avg_loss:.4f}, MAE: {avg_mae:.4f}, Acc: {within1_acc:.2f}%, binary_acc, {binary_acc:.2f}%")
        return {"val_loss": avg_loss, "val_mae": avg_mae, "within1_acc": within1_acc}
