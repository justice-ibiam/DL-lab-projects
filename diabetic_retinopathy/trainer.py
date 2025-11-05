import torch
import torch.nn as nn
import torch.optim as optim
import os
class Trainer:
    def __init__(self, cfg, train_loader, model, evaluator, device):
        self.cfg = cfg
        self.train_loader = train_loader
        self.model = model
        self.evaluator = evaluator
        self.device = device

        self.log_interval = cfg.log_interval
        self.eval_interval = cfg.eval_interval
        self.epochs = getattr(cfg, 'epochs', 50)

        self.optimizer = optim.AdamW(self.model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
        self.criterion = nn.MSELoss() #turning it into regression problem

        if getattr(cfg, "use_scheduler", False):
            self.scheduler = optim.lr_scheduler.ReduceLROnPlateau(
                self.optimizer, mode="min", factor = 0.5, patience=3
            )
        else:
            self.scheduler = None
        
        self.grad_clip = getattr(cfg, "grad_clip", None)
        self.checkpoint_dir = getattr(cfg, "checkpoint_dir", None)
        self.best_val_mae = float("inf")

    def save_checkpoint(self, epoch, tag="best"):
        if not self.checkpoint_dir:
            return
        os.makedirs(self.checkpoint_dir, exist_ok=True)
        ckpt_path = os.path.join(self.checkpoint_dir, f"ckpt_{tag}_epoch{epoch}.pt")
        torch.save({
            "epoch": epoch,
            "model_state": self.model.state_dict(),
            "optimizer_state": self.optimizer.state_dict(),
            "cfg": self.cfg,
        }, ckpt_path)
        print(f"Saved checkpoint: {ckpt_path}")

    def train(self):

        for epoch in range(1, self.epochs + 1):
            self.model.train()
            running_loss_sum = 0.0
            running_mae_sum = 0.0
            total_samples = 0

              

            for step, (x, y_true) in enumerate(self.train_loader):
                x = x.to(self.device)
                # ensure labels are floats shaped [B,1]
                y_true = y_true.float().to(self.device)
                if y_true.dim() > 1:
                    y_true = y_true.squeeze(1)

                self.optimizer.zero_grad()
                y_pred = self.model(x).squeeze()

                loss = self.criterion(y_pred, y_true)
                loss.backward()

                # optional gradient clipping
                if self.grad_clip is not None:
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.grad_clip)

                self.optimizer.step()

                batch_size = y_true.size(0)
                batch_mae = torch.mean(torch.abs(y_pred - y_true)).item()

                running_loss_sum += loss.item() * batch_size
                running_mae_sum += batch_mae * batch_size
                total_samples += batch_size

                if step % self.log_interval == 0:
                    print(f"Epoch [{epoch}/{self.epochs}], Step [{step}/{len(self.train_loader)}], "
                          f"Batch Loss: {loss.item():.4f}, Batch MAE: {batch_mae:.4f}")

            avg_loss = running_loss_sum / total_samples
            avg_mae = running_mae_sum / total_samples
            print(f"Epoch [{epoch}/{self.epochs}] Training — Avg Loss: {avg_loss:.4f}, Avg MAE: {avg_mae:.4f}")

            # validation + scheduler + checkpointing
            if epoch % self.eval_interval == 0:
                val_metrics = self.evaluator.eval()
                val_mae = val_metrics["val_mae"]
                val_loss = val_metrics["val_loss"]

                # scheduler step (if ReduceLROnPlateau)
                if self.scheduler is not None:
                    self.scheduler.step(val_loss)

                # save best by MAE
                if self.checkpoint_dir is not None and val_mae < self.best_val_mae:
                    self.best_val_mae = val_mae
                    self.save_checkpoint(epoch, tag="best")

        # final checkpoint
        if self.checkpoint_dir is not None:
            self.save_checkpoint(self.epochs, tag="final")
