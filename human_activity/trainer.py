import torch
import torch.nn as nn
import torch.optim as optim
import os
import wandb
from losses.focal_loss.focal_loss import FocalLoss
# from models.efficient_net_b0.utils import set_trainable_layers
# from models.util import set_trainable_layers
# from models.focal_loss.focal_loss import FocalLoss

class Trainer:
    def __init__(self, cfg, train_loader, model, evaluator, device, class_weights):
        self.cfg = cfg
        self.train_loader = train_loader
        self.model = model
        self.evaluator = evaluator
        self.device = device
        self.train_mode = cfg.train_mode
        self.model_name = cfg.model.name
        self.batch_size = cfg.dataset.batch_size
        # self.dropout_rate = cfg.model.dropout_rate
        # self.weight_decay = cfg.weight_decay
        self.lr = getattr(cfg, "lr",1e-3)
        self.log_interval = cfg.log_interval
        self.eval_interval = cfg.eval_interval
        self.epochs = getattr(cfg, "epochs", 50)
        # pos_weight = pos_weight.to(self.device)


        # self.criterion = nn.CrossEntropyLoss(weight=class_weights.to(device))
        self.criterion = FocalLoss(alpha=class_weights, gamma=2)
       


        self.optimizer = torch.optim.Adam(model.parameters(), lr=cfg.lr)
        # self.scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        #                                                             self.optimizer,
        #                                                             mode="min",
        #                                                             factor=0.5,
        #                                                             patience=3,
        #                                                         )

        # self.scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        #     self.optimizer, mode="min", factor=0.5, patience=3
        # ) if getattr(cfg, "use_scheduler", False) else None

        self.checkpoint_dir = getattr(cfg, "checkpoint_dir", None)
        self.best_val_loss = float("inf")

    def save_checkpoint(self, epoch, tag="best"):
        if not self.checkpoint_dir:
            return
        os.makedirs(self.checkpoint_dir, exist_ok=True)
        ckpt_path = os.path.join(self.checkpoint_dir, f"har_ckpt_{tag}_epoch{epoch}.pt")
        torch.save({
            "epoch": epoch,
            "model_state": self.model.state_dict(),
            "optimizer_state": self.optimizer.state_dict(),
            "cfg": self.cfg,
        }, ckpt_path)
        print(f"Saved checkpoint: {ckpt_path}")

    def train(self, epochs=10, lr=1e-4):

        # wandb.init(
        #     project="human-activity-recognition",
        #     name=f"{self.model_name}_lr{lr}",
        # )

        criterion = torch.nn.CrossEntropyLoss()

        print(f"\nTraining {self.model_name} on {self.device}\n")

        for epoch in range(1, epochs + 1):
            self.model.train()

            total_loss = 0.0
            total_correct = 0
            total_samples = 0

            for step, (x, y) in enumerate(self.train_loader):
                x = x.to(self.device)            # (B, T, 6)
                y = y.to(self.device)            # (B, T)

                self.optimizer.zero_grad()

                logits = self.model(x)           # (B, T, 12)

                # loss = criterion(
                #     logits.view(-1, logits.size(-1)),  # (B*T, 12)
                #     y.view(-1)                          # (B*T)
                # )

                loss = criterion(logits, y)

                loss.backward()
                self.optimizer.step()

                preds = logits.argmax(dim=-1)    # (B, T)
                correct = (preds == y).sum().item()

                total_loss += loss.item()
                total_correct += correct
                total_samples += y.numel()

                if step % self.log_interval == 0:
                    print(
                        f"Epoch [{epoch}/{epochs}] "
                        f"Step [{step}/{len(self.train_loader)}] "
                        f"Loss: {loss.item():.4f}"
                    )

            avg_loss = total_loss / len(self.train_loader)
            avg_acc = total_correct / total_samples

            print(f"Epoch {epoch}: Train Loss={avg_loss:.4f}, Train Acc={avg_acc:.4f}")

            # validation
            if epoch % self.eval_interval == 0:
                metrics = self.evaluator.eval()
                val_loss = metrics['val_loss']
                wandb.log({
                    "epoch": epoch,
                    "train_loss": avg_loss,
                    "train_acc": avg_acc,
                    **metrics,
                })

                if val_loss < self.best_val_loss:
                    best_metrics = metrics
                    self.best_val_loss = val_loss
                    self.save_checkpoint(epoch, tag='best')
        self.save_checkpoint(self.epochs, tag='final')
        # 6+
        # 
        # 
        # 
        # 
        # 
        # 
        # wandb.finish()
        return best_metrics