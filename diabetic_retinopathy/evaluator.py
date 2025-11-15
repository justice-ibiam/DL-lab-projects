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
        self.model.eval()  # set model to evaluation mode
        total_loss = 0.0
        correct = 0
        total = 0

        for step, (x, y_true) in enumerate(self.eval_loader):
            x, y_true = x.to(self.device), y_true.to(self.device)

            # Forward pass
            y_pred = self.model(x)

            # Compute loss
            #loss = self.criterion(y_pred, y_true)
            loss = self.criterion(y_pred, y_true.float().unsqueeze(1)) #match shope of model output
            total_loss += loss.item()

            # Compute accuracy
            #preds = torch.argmax(y_pred, dim=1)
            probs = torch.sigmoid(y_pred)  
            preds = (probs > 0.5).long().squeeze() # because it is binary
            correct += (preds == y_true).sum().item()
            total += y_true.size(0)

        # Compute averages
        avg_loss = total_loss / len(self.eval_loader)
        accuracy = correct / total

        print(f"[Validation] Loss: {avg_loss:.4f}, Accuracy: {accuracy*100:.2f}%")

        return avg_loss, accuracy
