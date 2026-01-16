import torch
import torch.nn as nn
import torch.optim as optim
import os
try:
    import wandb
    USE_WANDB = True
    wandb.init(
    project="diabetic-retinopathy",
    name=f"{self.model_name}_dropout{self.dropout_rate}_lr{lr}",
    )
    except ImportError:
        print("W&B nicht installiert, skipping logging")
        USE_WANDB = False
    except wandb.errors.UsageError as e:
        print(f"W&B init failed: {e}, skipping logging")
        USE_WANDB = False
from models.efficient_net_b0.utils import set_trainable_layers
from models.util import set_trainable_layers
from models.focal_loss.focal_loss import FocalLoss

class Trainer:
    def __init__(self, cfg, train_loader, model, evaluator, device, pos_weight):
        self.cfg = cfg
        self.train_loader = train_loader
        self.model = model
        self.evaluator = evaluator
        self.device = device
        self.train_mode = cfg.train_mode
        self.model_name = cfg.model.name
        self.batch_size = cfg.dataset.batch_size
        self.dropout_rate = cfg.model.dropout_rate
        self.weight_decay = cfg.weight_decay
        self.lr = getattr(cfg, "lr",1e-3)
        self.log_interval = cfg.log_interval
        self.eval_interval = cfg.eval_interval
        self.epochs = getattr(cfg, "epochs", 50)
        pos_weight = pos_weight.to(self.device)

        self.criterion = FocalLoss(gamma=2, alpha=0.25)


        self.optimizer = torch.optim.Adam(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
        self.scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
                                                                    self.optimizer,
                                                                    mode="min",
                                                                    factor=0.5,
                                                                    patience=3,
                                                                )

        # self.scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        #     self.optimizer, mode="min", factor=0.5, patience=3
        # ) if getattr(cfg, "use_scheduler", False) else None

        self.checkpoint_dir = getattr(cfg, "checkpoint_dir", None)
        self.checkpoint_name = cfg.checkpoint_name
        self.best_val_loss = float("inf")

    def save_checkpoint(self, epoch, tag="best"):
        if not self.checkpoint_dir:
            return
        os.makedirs(self.checkpoint_dir, exist_ok=True)
        ckpt_path = os.path.join(self.checkpoint_dir, self.checkpoint_name) #add checkpoint name per hydra config in .sh files
        torch.save({
            "epoch": epoch,
            "model_state": self.model.state_dict(),
            "optimizer_state": self.optimizer.state_dict(),
            "cfg": self.cfg,
        }, ckpt_path)
        print(f"Saved checkpoint: {ckpt_path}")

    def train(self, train_layers="fc", epochs=10, lr=1e-4):
        if self.train_mode in ["transfer_learning", 'finetune']:
            set_trainable_layers(self.model, train_layers, self.model_name)


        print(f"\nTraining {self.model_name} with dropout={self.dropout_rate} on {self.device}\n")

        for epoch in range(1, epochs + 1):

            self.model.train()
            running_loss = 0.0
            running_acc = 0.0
            total = 0

            for step, (x, y_true) in enumerate(self.train_loader):
                x = x.to(self.device)


                # Convert severity 0–4 → binary 0/1
                y_true = (y_true > 0).float().view(-1).to(self.device)

                self.optimizer.zero_grad()

                logits = self.model(x).view(-1)
                if step == 0:
                    print("logits mean:", logits.mean().item())
                    print("logits std:", logits.std().item())

                loss = self.criterion(logits, y_true)

                loss.backward()
                # print("grad fc3:", self.model.lin_3.weight.grad.abs().mean())
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                self.optimizer.step()

                # accuracy
                preds = (torch.sigmoid(logits) > 0.5).float()
                batch_acc = (preds == y_true).float().mean().item()

                batch_size = y_true.size(0)
                running_loss += loss.item() * batch_size
                running_acc += batch_acc * batch_size
                total += batch_size

                if step % self.log_interval == 0:
                    print(f"Epoch [{epoch}/{epochs}] Step [{step}/{len(self.train_loader)}] "
                          f"Loss: {loss.item():.4f}, Acc: {batch_acc:.4f}")

            avg_loss = running_loss / total
            avg_acc  = running_acc / total

            print(f"Epoch {epoch}: Train Loss={avg_loss:.4f}, Train Acc={avg_acc:.4f}")

            # Validation
            if epoch % self.eval_interval == 0:
                metrics = self.evaluator.eval()
                val_loss = metrics["val_loss"]
                if USE_WANDB:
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
        if USE_WANDB: wandb.finish()

