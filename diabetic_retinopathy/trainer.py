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
from losses.BalancedBCELoss.loss import BalancedBCELoss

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

        if cfg.train_mode == "pretrain":
            # Gradient accumulation settings
            self.accumulation_steps = cfg.get('accumulation_steps', 4)
            self.effective_batch_size = cfg.dataset.batch_size * self.accumulation_steps
            
            # Optimizer (adjust LR for effective batch size)
            base_lr = 1.5e-4
            # Scale LR with effective batch size
            scaled_lr = base_lr * (self.effective_batch_size / 256)  # 256 is reference
            scaled_lr = max(scaled_lr, 5e-5)  # Don't go too low
            
            self.optimizer = optim.AdamW(
                model.parameters(),
                lr=scaled_lr,
                weight_decay=0.05,
                betas=(0.9, 0.95)
            )
            
            print(f"\n Trainer initialized with gradient accumulation:")
            print(f"  Physical batch: {cfg.dataset.batch_size}")
            print(f"  Effective batch: {self.effective_batch_size}")
            print(f"  Learning rate: {scaled_lr:.6f}")
        else:
            # Use class weights if provided
            if pos_weight is not None:
                pos_weight_tensor = torch.tensor([pos_weight]).to(device)
                
                # Use balanced loss that prevents all-positive predictions
                self.criterion = BalancedBCELoss(
                    pos_weight=pos_weight_tensor,
                    target_pos_rate=0.196,
                    reg_strength=1.0  # Strong regularization to force balance
                )
            else:
                # self.criterion = nn.BCEWithLogitsLoss()
                self.criterion = FocalLoss(alpha=0.6, gamma=2.0)
                # print(f"Loss function: BCEWithLogitsLoss (no class weights)")
                print(f"using FocalLoss alpa=0.6, gamma=2.0")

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
                encoder_lr = 5e-5  # Good for encoder learning
                head_lr = 1e-4     # Reduced from 5e-2 (was too aggressive)
                
                self.optimizer = torch.optim.AdamW([
                    {'params': encoder_params, 'lr': encoder_lr, 'weight_decay': 0.1},
                    {'params': head_params, 'lr': head_lr, 'weight_decay': 0.1}
                ])
                
                print(f"\n Optimizer created:")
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
                self.optimizer, mode="min", factor=0.5, patience=10, min_lr=1e-6
            )

            self.checkpoint_dir = getattr(cfg, "checkpoint_dir", None)
            self.best_val_loss = float("inf")

    def save_checkpoint(self, epoch, loss, is_best=False):
        """Save model checkpoint."""
        from pathlib import Path
        
        checkpoint_dir = Path(self.cfg.get('checkpoint_dir', './checkpoints'))
        checkpoint_dir.mkdir(parents=True, exist_ok=True)
        
        checkpoint = {
            'epoch': epoch,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'loss': loss,
            'config': self.cfg
        }
        
        # Save latest
        torch.save(checkpoint, checkpoint_dir / 'finetune_latest.pt')
        
        # Save best
        if is_best:
            torch.save(checkpoint, checkpoint_dir / 'finetune_best.pt')
        
        # Save periodic
        if epoch % 10 == 0:
            torch.save(checkpoint, checkpoint_dir / f'finetune_epoch{epoch}.pt')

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

            if epoch <= 5:
                # Epochs 1-5: Freeze encoder, train head only
                for param in self.model.encoder.patch_embed.parameters():
                    param.requires_grad = False
                for param in self.model.encoder.blocks.parameters():
                    param.requires_grad = False
                for param in self.model.encoder.head.parameters():
                    param.requires_grad = True
                print(f"Epoch {epoch}: Training HEAD only")
                
            elif epoch <= 20:
                # Epochs 6-20: Unfreeze last 2 blocks
                for param in self.model.encoder.blocks[-2:].parameters():
                    param.requires_grad = True
                print(f"Epoch {epoch}: Training HEAD + last 2 blocks")
                
            elif epoch <= 50:
                # Epochs 21-50: Unfreeze last 4 blocks
                for param in self.model.encoder.blocks[-4:].parameters():
                    param.requires_grad = True
                print(f"Epoch {epoch}: Training HEAD + last 4 blocks")
                
            else:
                # Epochs 51+: Fine-tune everything (carefully)
                for param in self.model.parameters():
                    param.requires_grad = True
                print(f"Epoch {epoch}: Training FULL model")            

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

                self.optimizer.zero_grad()
                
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
                    self.save_checkpoint(epoch, val_loss, is_best=True)
                    print(f"   New best model saved (val_loss: {val_loss:.4f})")
            
            print(f"{'='*60}\n")

        self.save_checkpoint(self.epochs, val_loss, is_best=False)
        print("\n" + "="*60)
        print("Training Complete!")
        print(f"Best validation loss: {self.best_val_loss:.4f}")
        print("="*60)
        # wandb.finish()



    
    # def patchify(self, imgs):
    #     """
    #     Convert images to patches.
        
    #     Args:
    #         imgs: (B, 3, H, W)
    #     Returns:
    #         patches: (B, num_patches, patch_size*patch_size*3)
    #     """
    #     B, C, H, W = imgs.shape
    #     p = self.recon_patch_size
    #     h = self.grid_h
    #     w = self.grid_w
        
    #     # Reshape to patches
    #     x = imgs.reshape(B, C, h, p, w, p)
    #     x = x.permute(0, 2, 4, 3, 5, 1)  # (B, h, w, p, p, C)
    #     x = x.reshape(B, h * w, p * p * C)  # (B, num_patches, p*p*C)
        
    #     return x
    
    # def unpatchify(self, x):
    #     """
    #     Convert patches back to images.
        
    #     Args:
    #         x: (B, num_patches, patch_size*patch_size*3)
    #     Returns:
    #         imgs: (B, 3, H, W)
    #     """
    #     B = x.shape[0]
    #     p = self.recon_patch_size
    #     h = self.grid_h
    #     w = self.grid_w
        
    #     x = x.reshape(B, h, w, p, p, 3)
    #     x = x.permute(0, 5, 1, 3, 2, 4)  # (B, 3, h, p, w, p)
    #     x = x.reshape(B, 3, h * p, w * p)
        
    #     return x
    def pretrain_mae(self):
        """
        MAE pretraining loop.
        Model MUST have decoder components.
        """
        print("\n" + "="*60)
        print("Starting MAE Pretraining (Self-Supervised)")
        print("="*60)
        
        # Verify model has decoder
        if not hasattr(self.model, 'decoder'):
            raise RuntimeError(
                "Model doesn't have decoder! "
                "Cannot run pretrain mode on converted classifier. "
                "Create a fresh MAE model for pretraining."
            )
        
        for epoch in range(1, self.cfg.epochs + 1):
            self.model.train()
            epoch_loss = 0
            accumulated_loss = 0
            step_count = 0
            best_loss = float('inf')
            
            self.optimizer.zero_grad()
            
            for batch_idx, images in enumerate(self.train_loader):
                images = images.to(self.device)
                
                # Forward pass
                pred, mask, ids_restore = self.model(images)
                
                # Compute reconstruction loss
                loss = self.compute_loss(images, pred, mask)

                # Scale loss
                loss = loss / self.accumulation_steps
                
                # Backward
                self.optimizer.zero_grad()
                loss.backward()
                accumulated_loss += loss.item()
                
                # Update every accumulation_steps
                if (batch_idx + 1) % self.accumulation_steps == 0:
                    # Clip gradients
                    torch.nn.utils.clip_grad_norm_(
                        self.model.parameters(), 
                        max_norm=1.0
                    )
                self.optimizer.step()
                self.optimizer.zero_grad()

                # Log
                step_count += 1
                epoch_loss += accumulated_loss
                
                if step_count % (self.cfg.log_interval // self.accumulation_steps) == 0:
                    avg_loss = epoch_loss / step_count
                    progress = 100.0 * batch_idx / len(self.train_loader)
                    print(f"Epoch [{epoch}] [{progress:5.1f}%] "
                          f"Step [{step_count}] Loss: {accumulated_loss:.4f} "
                          f"(avg: {avg_loss:.4f})")
                
                accumulated_loss = 0
                
                epoch_loss += loss.item()
                    
                if epoch == 49:
                    self.visualize_reconstruction(images, pred, mask, ids_restore)
            
                    # Final update if needed
            if accumulated_loss > 0:
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
                self.optimizer.step()
                self.optimizer.zero_grad()
                epoch_loss += accumulated_loss
                step_count += 1
            
            avg_loss = epoch_loss / step_count if step_count > 0 else 0
            print(f"\nEpoch {epoch} Summary: Avg Loss = {avg_loss:.4f}")
            # Save checkpoint
            if avg_loss < best_loss:
                best_loss = avg_loss
                self.save_checkpoint(epoch, avg_loss, is_best=True)
                print(f" New best model saved! (loss: {avg_loss:.4f})")
            
            if epoch % 10 == 0:
                self.save_checkpoint(epoch, avg_loss, is_best=False)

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

        target_patches = self.model.patchify(imgs, patch_size=p)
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

    def compute_loss(self, imgs, pred, mask):
        """
        Compute MAE reconstruction loss (MSE on masked patches only).
        
        Args:
            imgs: (B, 3, H, W) - original images
            pred: (B, N, p*p*3) - predicted patches
            mask: (B, N) - binary mask (1 = masked)
        Returns:
            loss: scalar
        """
        # Patchify target
        target = self.model.patchify(imgs)  # (B, N, p*p*3)
        
        # Compute MSE loss per patch
        loss = (pred - target) ** 2
        loss = loss.mean(dim=-1)  # (B, N) - mean over patch pixels
        
        # Only compute loss on masked patches
        loss = (loss * mask).sum() / mask.sum()
        
        return loss
