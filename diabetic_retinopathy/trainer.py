import torch
import torch.nn as nn
import torch.optim as optim
import os
from models.resnet50.utils import set_trainable_layers, coral_loss, predict_ordinal
from models.coral_head.model import CoralHead
class Trainer:
    def __init__(self, cfg, train_loader, model, evaluator, device):
        self.cfg = cfg
        self.train_loader = train_loader
        self.model = model
        self.evaluator = evaluator
        self.device = device
        self.checkpoint_dir = getattr(cfg, "checkpoint_dir", None)

    def save_checkpoint(self, epoch, tag="final"):
        if not self.checkpoint_dir:
            return
        os.makedirs(self.checkpoint_dir, exist_ok=True)
        ckpt_path = os.path.join(self.checkpoint_dir, f"ckpt_{tag}_epoch{epoch}.pt")
        torch.save({
            "epoch": epoch,
            "model_state": self.model.state_dict(),
        }, ckpt_path)
        print(f"Saved checkpoint: {ckpt_path}")

    def pretrain_with_mse(self, lr=1e-3, epochs=5):
        """Pretrain the final layer as a regression head (temporary single-output)"""
        # Backup CORAL head and replace with linear regression head
        in_features = self.model.fc.in_features if hasattr(self.model.fc, "in_features") else self.model.fc.fc.in_features
        old_fc = self.model.fc
        self.model.fc = nn.Linear(in_features, 1)
        self.model.to(self.device)

        optimizer = torch.optim.Adam(self.model.parameters(), lr=lr)
        criterion = nn.MSELoss()

        print(f"🔹 Pretraining (fc) with MSE loss for {epochs} epochs")
        for epoch in range(epochs):
            self.model.train()
            running_loss = 0.0
            for x, y in self.train_loader:
                x, y = x.to(self.device), y.float().to(self.device)
                optimizer.zero_grad()
                outputs = self.model(x).squeeze(1)  # [B]
                loss = criterion(outputs, y)
                loss.backward()
                optimizer.step()
                running_loss += loss.item() * x.size(0)
            print(f"Pretrain Epoch {epoch+1}/{epochs} — Avg Loss: {running_loss/len(self.train_loader.dataset):.4f}")

        # Restore CORAL head
        self.model.fc = old_fc
        self.model.to(self.device)

    def finetune_with_coral(self, lr=1e-5, epochs=10, unfreeze_epoch=5):
        """Fine-tune the full model using CORAL ordinal regression"""
        optimizer = torch.optim.Adam(self.model.parameters(), lr=lr)
        criterion = coral_loss  # your CORAL loss function

        print(f"🔹 Fine-tuning full model with CORAL loss for {epochs} epochs")
        for epoch in range(1, epochs + 1):
            self.model.train()
            running_loss = 0.0
            for x, y in self.train_loader:
                x, y = x.to(self.device), y.long().to(self.device)
                optimizer.zero_grad()
                outputs = self.model(x)  # [B, num_classes-1]
                loss = criterion(outputs, y, self.device)
                loss.backward()
                optimizer.step()
                running_loss += loss.item() * x.size(0)

            print(f"Fine-tune Epoch {epoch}/{epochs} — Avg Loss: {running_loss/len(self.train_loader.dataset):.4f}")

            # Unfreeze backbone layers if specified
            if epoch == unfreeze_epoch:
                print(f"Unfreezing all layers at epoch {epoch}")
                set_trainable_layers(self.model, "all")
                optimizer = torch.optim.Adam(self.model.parameters(), lr=lr * 0.1)

            # Optionally run evaluation and save checkpoint
            if self.evaluator:
                val_metrics = self.evaluator.eval()
                print(f"[Validation] Loss: {val_metrics['val_loss']:.4f}, MAE: {val_metrics['val_mae']:.4f}")
                if self.checkpoint_dir:
                    self.save_checkpoint(epoch, tag="best")

        # Final checkpoint
        if self.checkpoint_dir:
            self.save_checkpoint(epochs, tag="final")

    def train_pipeline(self,
                       pretrain_lr=1e-3, pretrain_epochs=5,
                       finetune_lr=1e-5, finetune_epochs=10,
                       unfreeze_epoch=5):
        """Complete training pipeline: pretrain MSE -> finetune CORAL"""
        self.pretrain_with_mse(lr=pretrain_lr, epochs=pretrain_epochs)
        self.finetune_with_coral(lr=finetune_lr, epochs=finetune_epochs, unfreeze_epoch=unfreeze_epoch)

