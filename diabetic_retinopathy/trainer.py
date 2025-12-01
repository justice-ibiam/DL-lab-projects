import torch
import torch.nn as nn
import torch.optim as optim
import os
from models.resnet50.utils import set_trainable_layers 
#from models.basic_cnn.model import set_trainable_layers 
#import wandb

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
        self.criterion = nn.BCEWithLogitsLoss() #turning it into regression problem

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

    def train(self, mode="all", lr = 1e-3):
        set_trainable_layers(model=self.model, mode=mode)
        self.optimizer = optim.AdamW(self.model.parameters(), lr=lr, weight_decay=self.cfg.weight_decay)
        for epoch in range(1, self.cfg.epochs + 1):
            self.model.train()
            running_loss_sum = 0.0
       #     running_mae_sum = 0.0
            total_samples = 0


            for step, (x, y_true) in enumerate(self.train_loader):
                x = x.to(self.device)
                y_true = y_true.float().view(-1).to(self.device)

                self.optimizer.zero_grad()
                y_pred = self.model(x)
                y_pred = y_pred.view(-1)


                loss = self.criterion(y_pred, y_true)
                loss.backward()

                # optional gradient clipping
                if self.grad_clip is not None:
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.grad_clip)

                self.optimizer.step()

                batch_size = y_true.size(0)
                running_loss_sum += loss.item() * batch_size
                total_samples += batch_size

                if step % self.log_interval == 0:
                    print(f"Epoch [{epoch}/{self.epochs}], Step [{step}/{len(self.train_loader)}], "
                          f"Batch Loss: {loss.item():.4f}")

            avg_loss = running_loss_sum / total_samples
         #   avg_mae = running_mae_sum / total_samples
          #  avg_loss = running_loss_sum / len(self.train_loader)
 #           wandb.log({
  #              "train/loss_epoch": avg_loss,
   #             "epoch": epoch,
    #        })
            print(f"Epoch [{epoch}/{self.cfg.epochs}] Training — Avg Loss: {avg_loss:.4f}")

            # validation + scheduler + checkpointing
            if epoch % self.eval_interval == 0:
                val_metrics = self.evaluator.eval()
                val_loss, _ = val_metrics

                # scheduler step (if ReduceLROnPlateau)
                if self.scheduler is not None:
                    self.scheduler.step(val_loss)

                # save best by MAE
      #          if self.checkpoint_dir is not None and val_mae < self.best_val_mae:
       #             self.best_val_mae = val_mae
        #            self.save_checkpoint(epoch, tag="best")

        # final checkpoint
        if self.checkpoint_dir is not None:
            self.save_checkpoint(self.cfg.epochs, tag="final")
