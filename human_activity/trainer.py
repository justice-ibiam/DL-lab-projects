import torch
import torch.nn as nn
import torch.optim as optim
import os
import wandb

class Trainer:
    def __init__(self, cfg, train_loader, model, evaluator, device):
        self.cfg = cfg
        self.train_loader = train_loader
        self.model = model
        self.evaluator = evaluator
        self.device = device
        self.criterion = nn.CrossEntropyLoss()

        self.optimizer = torch.optim.Adam(lr=cfg.lr, weight_decay=cfg.weight_decay)
        self.scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
                                                                    self.optimizer,
                                                                    mode="min",
                                                                    factor=0.5,
                                                                    patience=3,
                                                                )

        self.checkpoint_dir = getattr(cfg, "checkpoint_dir", None)
        self.best_val_loss = float("inf")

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

        wandb.init(
            project="human_activity_recognition",
            name=None
        )

        for epoch in range(1, self.cfg.epochs + 1):

            self.model.train()
            running_loss = 0.0
            running_acc = 0.0
            total = 0

            for step, (x, y_true) in enumerate(self.train_loader):
                x = x.to(self.device)
                y_pred = self.model(x).view(-1)
                loss = self.criterion(y_pred, y_true)

                loss.backward()
                self.optimizer.step()

                # accuracy
                batch_acc = 0 #TODO: calculate batch accuracy


                batch_size = y_true.size(0)
                running_loss += loss.item() * batch_size
                running_acc += batch_acc * batch_size
                total += batch_size

                if step % self.log_interval == 0:
                    print(f"Epoch [{epoch}/{self.cfg.epochs}] Step [{step}/{len(self.train_loader)}] "
                          f"Loss: {loss.item():.4f}, Acc: {batch_acc:.4f}")

            avg_loss = running_loss / total
            avg_acc  = running_acc / total

            print(f"Epoch {epoch}: Train Loss={avg_loss:.4f}, Train Acc={avg_acc:.4f}")

            # Validation
            if epoch % self.eval_interval == 0:
                metrics = self.evaluator.eval()
                val_loss = metrics["val_loss"]

                wandb.log({
                    "epoch/train_loss": avg_loss,
                    "epoch/train_acc": avg_acc,
                    "epoch/val_loss": val_loss,
                    **metrics,
                },
                step=epoch)

                if self.scheduler:
                    self.scheduler.step(val_loss)

                if val_loss < self.best_val_loss:
                    self.best_val_loss = val_loss
                    self.save_checkpoint(epoch, tag="best")

        self.save_checkpoint(self.epochs, tag="final")
        wandb.finish()

