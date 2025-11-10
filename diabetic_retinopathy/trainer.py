import torch
import torch.nn as nn
import torch.optim as optim
import os
from models.resnet50.utils import set_trainable_layers
class Trainer:
    def __init__(self, cfg, train_loader, model, evaluator, device):
        self.cfg = cfg
        self.train_loader = train_loader
        self.model = model
        self.evaluator = evaluator
        self.device = device

        self.log_interval = cfg.log_interval
        self.eval_interval = cfg.eval_interval
        self.criterion = nn.MSELoss()
        self.grad_clip = getattr(cfg, "grad_clip", None)
        self.checkpoint_dir = getattr(cfg, "checkpoint_dir", "checkpoints")
        os.makedirs(self.checkpoint_dir, exist_ok=True)
        self.best_val_mae = float("inf")

    def save_checkpoint(self, epoch, tag="best"):
        ckpt_path = os.path.join(self.checkpoint_dir, f"ckpt_{tag}_epoch{epoch}.pt")
        torch.save({
            "epoch": epoch,
            "model_state": self.model.state_dict(),
            "cfg": self.cfg,
        }, ckpt_path)
        print(f"✅ Saved checkpoint: {ckpt_path}")

    def train_stage(self, train_layers, lr, epochs, tag):
        set_trainable_layers(self.model, train_layers)
        optimizer = optim.Adam(filter(lambda p: p.requires_grad, self.model.parameters()), lr=lr)

        for epoch in range(1, epochs + 1):
            self.model.train()
            running_loss_sum, running_mae_sum, total_samples = 0.0, 0.0, 0

            for step, (x, y_true) in enumerate(self.train_loader):
                x, y_true = x.to(self.device), y_true.float().to(self.device)
                y_true = y_true.view(-1)
                optimizer.zero_grad()

                y_pred = self.model(x).view(-1)
                loss = self.criterion(y_pred, y_true)
                loss.backward()

                if self.grad_clip:
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.grad_clip)

                optimizer.step()

                batch_size = y_true.size(0)
                batch_mae = torch.mean(torch.abs(y_pred - y_true)).item()
                running_loss_sum += loss.item() * batch_size
                running_mae_sum += batch_mae * batch_size
                total_samples += batch_size

                if step % self.log_interval == 0:
                    print(f"[{tag}] Epoch {epoch}/{epochs} | Step {step}/{len(self.train_loader)} "
                          f"| Loss: {loss.item():.4f}, MAE: {batch_mae:.4f}")

            avg_loss = running_loss_sum / total_samples
            avg_mae = running_mae_sum / total_samples
            print(f"[{tag}] Epoch {epoch}/{epochs} — Avg Loss: {avg_loss:.4f}, Avg MAE: {avg_mae:.4f}")

            # Validation
            if epoch % self.eval_interval == 0:
                val_metrics = self.evaluator.eval()
                val_mae = val_metrics["val_mae"]
                if val_mae < self.best_val_mae:
                    self.best_val_mae = val_mae
                    self.save_checkpoint(epoch, tag)

        # Save final model for this stage
        self.save_checkpoint(epochs, tag=f"{tag}_final")
