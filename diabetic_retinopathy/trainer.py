import torch
import torch.nn as nn
import torch.optim as optim
class Trainer:
    def __init__(self, cfg, train_loader, model, evaluator, device):
        self.cfg = cfg
        self.train_loader = train_loader
        self.model = model
        self.evaluator = evaluator
        self.device = device

        self.log_interval = cfg.log_interval
        self.eval_interval = cfg.eval_interval
        self.epochs = cfg.epochs

        self.optimizer = optim.AdamW(self.model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
        self.criterion = nn.BCEWithLogitsLoss() #turning it into binary classification problemith

    def train(self):
        self.model.train()
        print('Criterion reduction:', self.criterion.reduction)

        for epoch in range(self.epochs):
            running_loss = 0.0  

            for step, (x, y_true) in enumerate(self.train_loader):
                x, y_true = x.to(self.device), y_true.to(self.device)

                self.optimizer.zero_grad()
                y_pred = self.model(x)
                #loss = self.criterion(y_pred, y_true)
                loss = self.criterion(y_pred, y_true.float().unsqueeze(1))

                loss.backward()
                self.optimizer.step()

                # accumulate total loss
                running_loss += loss.item()

                if step % self.log_interval == 0:
                    print(f"Epoch [{epoch+1}/{self.epochs}], Step [{step}], Batch Loss: {loss.item():.4f}")

            # compute mean loss for this epoch
            avg_loss = running_loss / len(self.train_loader)
            print(f"Epoch [{epoch+1}/{self.epochs}], Average Training Loss: {avg_loss:.4f}")

            if epoch % self.eval_interval == 0:
                self.evaluator.eval()
