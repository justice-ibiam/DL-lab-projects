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
        # print(f"Class weights before scaling:{class_weights}")
        # scaled_weights = torch.clamp(class_weights, min=0.5, max=2.0)
        # print(f"Class weights after scaling: {scaled_weights}")
        # self.criterion = nn.CrossEntropyLoss(weight=scaled_weights.to(device), label_smoothing=0.1)
        # self.criterion = nn.CrossEntropyLoss()
        alpha = class_weights / class_weights.sum()
        #self.criterion = FocalLoss(alpha=alpha, gamma=1.0)
        self.criterion = nn.CrossEntropyLoss()
       


        self.optimizer = torch.optim.Adam(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
        self.scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
                                                                    self.optimizer,
                                                                    mode="min",
                                                                    factor=0.5,
                                                                    patience=7,
                                                                )

        # self.scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        #     self.optimizer, mode="min", factor=0.5, patience=3
        # ) if getattr(cfg, "use_scheduler", False) else None

        self.checkpoint_dir = getattr(cfg, "checkpoint_dir", None)
        self.best_val_loss = float("inf")

        # Early stopping
        self.early_stopping_patience = 15
        self.early_stopping_counter = 0
        self.best_val_loss = float("inf")
        self.best_val_acc = 0.0
        
        # Gradient clipping
        self.max_grad_norm = 1.0
        
        self.checkpoint_dir = getattr(cfg, "checkpoint_dir", None)


    def save_checkpoint(self, epoch, tag="best"):
        if not self.checkpoint_dir:
            return
        os.makedirs(self.checkpoint_dir, exist_ok=True)
        ckpt_path = os.path.join(self.checkpoint_dir, f"har_multiple_ckpt_{tag}_epoch{epoch}.pt")
        torch.save({
            "epoch": epoch,
            "model_state": self.model.state_dict(),
            "optimizer_state": self.optimizer.state_dict(),
            "cfg": self.cfg,
        }, ckpt_path)
        print(f"Saved checkpoint: {ckpt_path}")

    def train(self, epochs=10, lr=1e-4):
        wandb.init(
            project="human-activity-recognition",
            name=f"{self.model_name}_improved_lr{lr}",
        )

        print(f"\nTraining {self.model_name} on {self.device}\n")
        print(f"Using AdamW with weight_decay=1e-4")
        print(f"Early stopping patience: {self.early_stopping_patience}")
        print(f"Gradient clipping: {self.max_grad_norm}\n")

        for epoch in range(1, epochs + 1):
            self.model.train()

            total_loss = 0.0
            total_correct = 0
            total_samples = 0

            for step, (x, y) in enumerate(self.train_loader):
                x = x.to(self.device)
                y = y.to(self.device)

                self.optimizer.zero_grad()
                logits = self.model(x).to(self.device)
                loss = self.criterion(logits, y)
                
                loss.backward()
                
                #  Gradient clipping 
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.max_grad_norm)
                
                self.optimizer.step()

                preds = logits.argmax(dim=-1)
 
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

            # Validation
            if epoch % self.eval_interval == 0:
                metrics = self.evaluator.eval()
                val_loss = metrics['val_loss']
                val_acc = metrics['val_accuracy']
                
                # Update learning rate based on validation loss
                self.scheduler.step(val_loss)
                
                wandb.log({
                    "epoch": epoch,
                    "train_loss": avg_loss,
                    "train_acc": avg_acc,
                    "learning_rate": self.optimizer.param_groups[0]['lr'],
                    **metrics,
                })

                print(f"Current LR: {self.optimizer.param_groups[0]['lr']:.6f}")

                #  Track best model by validation accuracy 
                if val_acc > self.best_val_acc:
                    self.best_val_acc = val_acc
                    self.best_val_loss = val_loss
                    self.save_checkpoint(epoch, tag='best')
                    self.early_stopping_counter = 0
                    print(f"✓ New best model! Val Acc: {val_acc:.4f}")
                else:
                    self.early_stopping_counter += 1
                    print(f"Early stopping counter: {self.early_stopping_counter}/{self.early_stopping_patience}")
                
                # Early stopping
                if self.early_stopping_counter >= self.early_stopping_patience:
                    print(f"\n⚠ Early stopping triggered at epoch {epoch}")
                    print(f"Best validation accuracy: {self.best_val_acc:.4f}")
                    break
        
        self.save_checkpoint(epoch, tag='final')
        print(f"\nTraining completed. Best Val Acc: {self.best_val_acc:.4f}")
        wandb.finish()