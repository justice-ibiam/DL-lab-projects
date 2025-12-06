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
    def __init__(self, cfg, train_loader, model, evaluator, device, pos_weight=None):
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
        self.lr = getattr(cfg, "lr", 1e-3)
        self.log_interval = cfg.log_interval
        self.eval_interval = cfg.eval_interval
        self.epochs = getattr(cfg, "epochs", 50)

        # Use class weights if provided
        if pos_weight is not None:
            self.criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
            print(f"Loss function: BCEWithLogitsLoss with pos_weight={pos_weight.item():.3f}")
        else:
            self.criterion = nn.BCEWithLogitsLoss()
            print(f"Loss function: BCEWithLogitsLoss (no class weights)")

        # Setup optimizer with differential learning rates for fine-tuning
        if self.model_name == 'vit' and self.train_mode == 'finetune':
            print("\n" + "="*70)
            print("Setting up optimizer for ViT fine-tuning")
            print("="*70)
            
            encoder_params = []
            head_params = []
            
            # Collect ALL parameters - be explicit about what we're collecting
            print("\nCollecting parameters...")
            for name, param in model.named_parameters():
                if not param.requires_grad:
                    print(f"  SKIPPING (frozen): {name}")
                    continue
                
                # Check if parameter belongs to head by checking name
                if 'head' in name:
                    head_params.append(param)
                    if len(head_params) <= 5:  # Only print first few
                        print(f"  HEAD: {name} (shape: {param.shape})")
                else:
                    encoder_params.append(param)
                    if len(encoder_params) <= 5:  # Only print first few
                        print(f"  ENCODER: {name} (shape: {param.shape})")
            
            if len(encoder_params) > 5:
                print(f"  ... and {len(encoder_params) - 5} more encoder parameters")
            if len(head_params) > 5:
                print(f"  ... and {len(head_params) - 5} more head parameters")
            
            print(f"\nParameter collection summary:")
            print(f"  Encoder params collected: {len(encoder_params)}")
            print(f"  Head params collected: {len(head_params)}")
            
            # Validate
            if len(head_params) == 0:
                raise RuntimeError(
                    "No head parameters found! "
                    "Make sure convert_to_classifier() was called."
                )
            
            if len(encoder_params) < 100:
                print(f"\n{'='*70}")
                print(f"  CRITICAL WARNING")
                print(f"{'='*70}")
                print(f"Only {len(encoder_params)} encoder parameters found!")
                print(f"Expected: ~152 encoder parameter tensors")
                print(f"This means the encoder is NOT being trained!")
                print(f"\nPossible causes:")
                print(f"  1. Encoder parameters are frozen (requires_grad=False)")
                print(f"  2. Model checkpoint loading failed")
                print(f"  3. Model structure is incorrect")
                print(f"{'='*70}\n")
            
            # Use appropriate learning rates
            # Reduced head_lr to prevent "always predict one class" issue
            encoder_lr = 1e-4  # Good for encoder learning
            head_lr = 1e-3     # Reduced from 5e-2 (was too aggressive)
            
            self.optimizer = torch.optim.AdamW([
                {'params': encoder_params, 'lr': encoder_lr, 'weight_decay': 1e-5},
                {'params': head_params, 'lr': head_lr, 'weight_decay': 1e-5}
            ])
            
            print(f"\n✓ Optimizer created:")
            print(f"  Group 0 (encoder): {len(encoder_params)} params, lr={encoder_lr:.2e}")
            print(f"  Group 1 (head): {len(head_params)} params, lr={head_lr:.2e}")
            print("="*70)
        else:
            self.optimizer = torch.optim.AdamW(
                filter(lambda p: p.requires_grad, model.parameters()),
                lr=self.lr,
                weight_decay=self.weight_decay
            )
            print(f"\nOptimizer created with lr={self.lr}")
        
        # Verify optimizer
        seen = set()
        for i, g in enumerate(self.optimizer.param_groups):
            print(f"  group {i}: {len(g['params'])} params, lr={g.get('lr'):.2e}")
            for p in g['params']:
                assert id(p) not in seen, "duplicate param!"
                seen.add(id(p))
        print("  ✓ No duplicates in optimizer")

        self.scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            self.optimizer, mode="min", factor=0.5, patience=3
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
        print(f"\n{'='*60}")
        print(f"Training {self.model_name} (mode: {self.train_mode})")
        print(f"Dropout: {self.dropout_rate}, Device: {self.device}")
        print(f"{'='*60}\n")
        
        # Verify model configuration
        self.model.train()
        trainable_params = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
        total_params = sum(p.numel() for p in self.model.parameters())
        print(f"Trainable parameters: {trainable_params:,} / {total_params:,}\n")
        
        for epoch in range(1, epochs + 1):
            self.model.train()
            running_loss = 0.0
            running_acc = 0.0
            total = 0

            for step, (x, y_true) in enumerate(self.train_loader):
                x = x.to(self.device)
                y_true = (y_true > 0).float().unsqueeze(1).to(self.device)

                # First batch diagnostics
                if step == 0 and epoch == 1:
                    pos_count = y_true.sum().item()
                    print(f"First batch info:")
                    print(f"  Class distribution: {pos_count}/{len(y_true)} positive ({pos_count/len(y_true)*100:.1f}%)")
                    print(f"  Unique labels: {y_true.unique().tolist()}\n")

                self.optimizer.zero_grad()
                
                # Forward pass
                if self.model_name == 'vit' and self.train_mode == 'finetune':
                    logits = self.model.forward_classifier(x)
                else:
                    logits = self.model(x, train_mode=self.train_mode)
                
                # Compute loss
                loss = self.criterion(logits, y_true)
                
                # Backward pass
                loss.backward()
                
                # Gradient clipping
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                
                # Optimizer step
                self.optimizer.step()

                # Calculate accuracy
                with torch.no_grad():
                    preds = (torch.sigmoid(logits) > 0.5).float()
                    batch_acc = (preds == y_true).float().mean().item()

                batch_size = y_true.size(0)
                running_loss += loss.item() * batch_size
                running_acc += batch_acc * batch_size
                total += batch_size

                # Logging
                if step % self.log_interval == 0:
                    current_lr = self.optimizer.param_groups[-1]['lr']
                    print(f"Epoch [{epoch}/{epochs}] Step [{step}/{len(self.train_loader)}] "
                          f"Loss: {loss.item():.4f}, Acc: {batch_acc:.4f}, LR: {current_lr:.6f}")
            
            # Epoch summary
            avg_loss = running_loss / total
            avg_acc = running_acc / total
            print(f"\n{'='*60}")
            print(f"Epoch {epoch}/{epochs} Summary:")
            print(f"  Train Loss: {avg_loss:.4f}")
            print(f"  Train Acc:  {avg_acc:.4f}")
            
            # Validation
            if epoch % self.eval_interval == 0:
                print(f"\nRunning validation...")
                metrics = self.evaluator.eval()
                val_loss = metrics.get("val_loss", float('inf'))
                val_acc = metrics.get("val_acc", 0.0)
                
                print(f"  Val Loss: {val_loss:.4f}")
                print(f"  Val Acc:  {val_acc:.4f}")

                if self.scheduler:
                    old_lr = self.optimizer.param_groups[-1]['lr']
                    self.scheduler.step(val_loss)
                    new_lr = self.optimizer.param_groups[-1]['lr']
                    if new_lr < old_lr:
                        print(f"  Learning rate reduced: {old_lr:.2e} -> {new_lr:.2e}")

                if val_loss < self.best_val_loss:
                    self.best_val_loss = val_loss
                    self.save_checkpoint(epoch, tag="best")
                    print(f"  ✓ New best model saved (val_loss: {val_loss:.4f})")
            
            print(f"{'='*60}\n")

        self.save_checkpoint(self.epochs, tag="final")
        print("\n" + "="*60)
        print("Training Complete!")
        print(f"Best validation loss: {self.best_val_loss:.4f}")
        print("="*60)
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

    def print_grad_stats(self, mod, name):
        """Helper function to print gradient statistics"""
        total = 0.0
        count = 0
        for p in mod.parameters():
            if p.grad is None: 
                print(f"NO GRAD in {name}")
                return
            total += p.grad.detach().abs().mean().item()
            count += 1
        if count > 0:
            print(f"{name} mean abs grad = {total/count:.6f} ({count} params)")
