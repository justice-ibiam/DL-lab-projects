import torch
import torch.nn as nn
import torch.optim as optim
import os
import wandb
from models.efficient_net_b0.utils import set_trainable_layers
from models.util import set_trainable_layers
from models.focal_loss.focal_loss import FocalLoss
from models.vit.vit import VisionTransformer
from models.vit.mae import MAE
import time
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from torchvision.utils import make_grid
from torch.cuda.amp import autocast


class Trainer:
    def __init__(self, cfg, train_loader, model, evaluator, device):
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
    

        self.criterion = FocalLoss(gamma=2, alpha=0.25)

        if self.model_name == 'vit' and not self.train_mode == 'pretrain':
            encoder_params = list(self.model.encoder.parameters())
            head_params = list(self.model.head.parameters())
            self.optimizer = torch.optim.AdamW([
                {'params': encoder_params, 'lr': 1e-5},
                {'params': head_params,    'lr': 1e-4},
            ], weight_decay=1e-5)
        else:
            self.optimizer = torch.optim.Adam(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)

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

    def train(self, train_layers="fc", epochs=10, lr=1e-4):
        if self.train_mode in ["transfer_learning", 'finetune']:
            set_trainable_layers(self.model, train_layers, self.model_name)
        if self.train_mode in ['fc', 'classifier'] and self.model_name:
            self.optimizer = torch.optim.Adam(
                filter(lambda p: p.requires_grad, self.model.parameters()),
                lr=1e-4
            )
        for name, param in self.model.named_parameters():
            print(name, param.requires_grad)
                    
        # wandb.init(
        #     project="diabetic-retinopathy",
        #     name=f"{self.model_name}_dropout{self.dropout_rate}_lr{lr}",
        # )

        print(f"\nTraining {self.model_name} with dropout={self.dropout_rate} on {self.device}\n")

        for epoch in range(1, epochs + 1):

            self.model.train()
            running_loss = 0.0
            running_acc = 0.0
            total = 0

            for step, (x, y_true) in enumerate(self.train_loader):
                x = x.to(self.device)


                # Convert severity 0–4 → binary 0/1
                y_true = (y_true > 0).float().unsqueeze(1).to(self.device)

                self.optimizer.zero_grad()
                if self.model_name == 'vit' and self.train_mode=='finetune':
                    logits = self.model.forward_classifier(x)
                        
                    # print("logits.shape:", logits.shape)  
                    # print("y_true.shape:", y_true.shape)  
                else:
                    logits = self.model(x, train_mode=self.train_mode).view(-1)
                loss = self.criterion(logits, y_true)
                if step == 0:
                    print("logits mean:", logits.mean().item())
                    print("logits std:", logits.std().item())

                    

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
                # metrics = self.evaluator.eval()#for debug 

                if step % self.log_interval == 0:
                    print(f"Epoch [{epoch}/{epochs}] Step [{step}/{len(self.train_loader)}] "
                          f"Loss: {loss.item():.4f}, Acc: {batch_acc:.4f}")

            avg_loss = running_loss / total
            avg_acc  = running_acc / total

            print(f"Epoch {epoch}: Train Loss={avg_loss:.4f}, Train Acc={avg_acc:.4f}")
            if epoch > 0 and epoch % 3==0:
                # Validation
                if epoch % self.eval_interval == 0:
                    metrics = self.evaluator.eval()
                    val_loss = metrics["val_loss"]

                    # wandb.log({
                    #     "epoch/train_loss": avg_loss,
                    #     "epoch/train_acc": avg_acc,
                    #     "epoch/val_loss": val_loss,
                    #     **metrics,
                    # },
                    # step=epoch)

                    if self.scheduler:
                        self.scheduler.step(val_loss)

                    if val_loss < self.best_val_loss:
                        self.best_val_loss = val_loss
                        self.save_checkpoint(epoch, tag="best")

        self.save_checkpoint(self.epochs, tag="final")
        # wandb.finish()


    def patchify(self, imgs, patch_size=16):
        B, C, H, W = imgs.shape
        assert H % patch_size == 0

        p = patch_size
        h = H // p
        w = W // p

        patches = imgs.reshape(B, C, h, p, w, p)
        patches = patches.permute(0, 2, 4, 1, 3, 5)
        patches = patches.reshape(B, h*w, C*p*p)
        return patches

    def pretrain_mae(self):

        optimizer = torch.optim.AdamW(self.model.parameters(), lr=self.lr)
        start = time.time()
        # Training
        for epoch in range(self.epochs):
            for i, (imgs, _) in enumerate(self.train_loader):
                if i == 10:
                    print("Seconds for 10 batches:", time.time() - start)
                    break
                imgs = imgs.to(self.device)

                pred, mask, ids_restore = self.model(imgs)
                target = self.patchify(imgs)
                # print(mask.sum(), mask.shape)


                # t = target.flatten().detach()
                # p = pred.flatten().detach()
                # print("target mean/std", t.mean().item(), t.std().item(), "pred mean/std", p.mean().item(), p.std().item())


                mask = mask.unsqueeze(-1).to(pred.dtype)

                patch_dim = pred.size(-1)   # e.g. 768
                loss = ((pred - target) ** 2 * mask).sum() / (mask.sum() * patch_dim)

                

                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

                if epoch == 49 and i == 0:
                    self.visualize_reconstruction(imgs, pred, mask, ids_restore, patch_size=16)


                # if epoch==0 and i==0:
                #     print("pred.shape", pred.shape, "target.shape", target.shape)
                #     print("mask.sum()", mask.sum().item(), "mask mean", mask.float().mean().item())
                #     print("ids_restore[0,:8]", ids_retore[0,:8].cpu().numpy())


            print(f"Epoch {epoch} | Loss: {loss.item():.4f}")

        torch.save(self.model.state_dict(), "/Users/justicealuu/dl-lab-25w-team07/checkpoints/mae_pretrained2.pt")

    def visualize_reconstruction(self, imgs, pred, mask, ids_restore, patch_size=16):
        """
        Visualize original images, reconstructed images, and reconstruction error.

        Args:
            imgs: (B, C, H, W) original images
            pred: (B, N, patch_dim) predicted patches
            mask: (B, N) boolean mask (1 = masked)
            ids_restore: (B, N) indices to restore original order
            patch_size: int, size of each patch
        """
        B, C, H, W = imgs.shape
        N = pred.size(1)
        p = patch_size
        patch_dim = pred.size(-1)

        # Reorder patches using ids_restore
        pred_full = torch.zeros(B, N, patch_dim, device=pred.device)
        pred_full.scatter_(1, ids_restore.unsqueeze(-1).repeat(1, 1, patch_dim), pred)

        # Unpatchify: (B, N, patch_dim) -> (B, C, H, W)
        h = H // p
        w = W // p
        pred_patches = pred_full.reshape(B, h, w, C, p, p)
        pred_patches = pred_patches.permute(0, 3, 1, 4, 2, 5)
        imgs_reconstructed = pred_patches.reshape(B, C, H, W)

        # Fill in unmasked patches with original image
        mask_expanded = mask.expand(-1, -1, patch_dim)

        target_patches = self.patchify(imgs, patch_size=p)
        pred_full[mask_expanded == 0] = target_patches[mask_expanded == 0]

        # Unpatchify filled prediction
        filled_patches = pred_full.reshape(B, h, w, C, p, p).permute(0, 3, 1, 4, 2, 5).reshape(B, C, H, W)

        # Normalize for display
        def normalize_img(img):
            img = img - img.min()
            img = img / (img.max() + 1e-8)
            return img

        # Loop through a few examples
        for i in range(min(4, B)):
            plt.figure(figsize=(12, 4))

            # Original image
            plt.subplot(1, 3, 1)
            plt.title("Original")
            plt.imshow(normalize_img(imgs[i].permute(1, 2, 0).detach().cpu().numpy()))
            plt.axis("off")

            # Reconstructed image (with unmasked patches replaced)
            plt.subplot(1, 3, 2)
            plt.title("Reconstruction")
            plt.imshow(normalize_img(filled_patches[i].permute(1, 2, 0).detach().cpu().numpy()))
            plt.axis("off")

            # Error map
            plt.subplot(1, 3, 3)
            plt.title("Error")
            err = (filled_patches[i] - imgs[i]).abs()
            err = err / (err.max() + 1e-8)
            # plt.imshow(err.permute(1, 2, 0).detach().cpu().numpy())
            plt.savefig(f"reconstruction_{i}.png")
            plt.close()
