import torch
import torch.nn as nn
import math

class MAE(nn.Module):
    def __init__(
        self,
        encoder,
        img_size=256,
        encoder_dim=384,
        decoder_dim=256,
        decoder_depth=4,
        mask_ratio=0.75,
    ):
        super().__init__()
        self.encoder = encoder
        self.mask_ratio = mask_ratio
        self.img_size = img_size
        
        # ============================================================
        # CRITICAL FIX: Get num_patches correctly
        # ============================================================
        
        # Method 1: Direct from patch_embed
        if hasattr(encoder.patch_embed, 'num_patches'):
            num_patches = encoder.patch_embed.num_patches
            print(f"Got num_patches from patch_embed.num_patches: {num_patches}")
        
        # Method 2: Calculate from grid_size (for ConvStem)
        elif hasattr(encoder.patch_embed, 'grid_size'):
            grid_h, grid_w = encoder.patch_embed.grid_size
            num_patches = grid_h * grid_w
            print(f"Calculated num_patches from grid_size ({grid_h}×{grid_w}): {num_patches}")
        
        # Method 3: Run a forward pass to detect
        else:
            print("Warning: Could not detect num_patches, running test forward pass...")
            with torch.no_grad():
                test_img = torch.randn(1, 3, img_size, img_size)
                test_patches = encoder.patch_embed(test_img)
                num_patches = test_patches.shape[1]
            print(f"Detected num_patches from forward pass: {num_patches}")
        
        self.num_patches = num_patches
        
        # Get reconstruction patch size
        if hasattr(encoder.patch_embed, 'grid_size'):
            # ConvStem
            self.grid_h, self.grid_w = encoder.patch_embed.grid_size
            self.recon_patch_size = img_size // self.grid_h
        elif hasattr(encoder.patch_embed, 'patch_size'):
            # Standard PatchEmbed
            self.recon_patch_size = encoder.patch_embed.patch_size
            self.grid_h = self.grid_w = img_size // self.recon_patch_size
        else:
            # Fallback
            self.grid_h = self.grid_w = int(num_patches ** 0.5)
            self.recon_patch_size = img_size // self.grid_h
        
        print(f"\nMAE Configuration:")
        print(f"  Image size: {img_size}×{img_size}")
        print(f"  Grid size: {self.grid_h}×{self.grid_w}")
        print(f"  Num patches: {num_patches}")
        print(f"  Reconstruction patch size: {self.recon_patch_size}×{self.recon_patch_size}")
        print(f"  Encoder dim: {encoder_dim}")
        print(f"  Decoder dim: {decoder_dim}")
        print(f"  Mask ratio: {mask_ratio}")
        
        # Verify consistency
        assert num_patches == self.grid_h * self.grid_w, \
            f"Inconsistent num_patches: {num_patches} != {self.grid_h}×{self.grid_w}"
        
        # ============================================================
        # Initialize MAE components with CORRECT num_patches
        # ============================================================
        
        # Mask token
        self.mask_token = nn.Parameter(torch.zeros(1, 1, encoder_dim))
        
        # Decoder
        self.decoder_embed = nn.Linear(encoder_dim, decoder_dim)
        
        # CRITICAL: Use correct num_patches here!
        self.decoder_pos_embed = nn.Parameter(
            torch.zeros(1, num_patches, decoder_dim)
        )
        
        decoder_layer = nn.TransformerEncoderLayer(
            d_model=decoder_dim,
            nhead=8,
            dim_feedforward=decoder_dim * 4,
            batch_first=True,
        )
        self.decoder = nn.TransformerEncoder(decoder_layer, num_layers=decoder_depth)
        
        self.decoder_norm = nn.LayerNorm(decoder_dim)
        
        # Output prediction
        patch_dim = self.recon_patch_size * self.recon_patch_size * 3
        self.decoder_pred = nn.Linear(decoder_dim, patch_dim)
        
        # Initialize
        nn.init.trunc_normal_(self.mask_token, std=0.02)
        nn.init.trunc_normal_(self.decoder_pos_embed, std=0.02)
        
        print(f"\n✓ MAE initialized successfully")
        print(f"  decoder_pos_embed shape: {self.decoder_pos_embed.shape}")
    
    def patchify(self, imgs):
        """
        Convert images to patches.
        
        Args:
            imgs: (B, 3, H, W)
        Returns:
            patches: (B, num_patches, patch_size*patch_size*3)
        """
        B, C, H, W = imgs.shape
        p = self.recon_patch_size
        h = self.grid_h
        w = self.grid_w
        
        # Reshape to patches
        x = imgs.reshape(B, C, h, p, w, p)
        x = x.permute(0, 2, 4, 3, 5, 1)  # (B, h, w, p, p, C)
        x = x.reshape(B, h * w, p * p * C)  # (B, num_patches, p*p*C)
        
        return x
    
    def unpatchify(self, x):
        """
        Convert patches back to images.
        
        Args:
            x: (B, num_patches, patch_size*patch_size*3)
        Returns:
            imgs: (B, 3, H, W)
        """
        B = x.shape[0]
        p = self.recon_patch_size
        h = self.grid_h
        w = self.grid_w
        
        x = x.reshape(B, h, w, p, p, 3)
        x = x.permute(0, 5, 1, 3, 2, 4)  # (B, 3, h, p, w, p)
        x = x.reshape(B, 3, h * p, w * p)
        
        return x
    
    def random_masking(self, x):
        """Random masking."""
        B, N, D = x.shape
        len_keep = int(N * (1 - self.mask_ratio))
        
        noise = torch.rand(B, N, device=x.device)
        ids_shuffle = torch.argsort(noise, dim=1)
        ids_restore = torch.argsort(ids_shuffle, dim=1)
        
        ids_keep = ids_shuffle[:, :len_keep]
        
        mask = torch.ones(B, N, device=x.device)
        mask[:, :len_keep] = 0
        mask = torch.gather(mask, 1, ids_restore)
        
        x_masked = torch.gather(x, 1, ids_keep.unsqueeze(-1).expand(-1, -1, D))
        
        return x_masked, ids_restore, ids_keep, mask
    


    def forward(self, imgs):
        """MAE forward pass."""
        # Encode
        x = self.encoder.patch_embed(imgs)  # (B, N, D)
        B, N, C = x.shape
        
        # Verify shapes match
        assert N == self.num_patches, \
            f"Shape mismatch! Forward pass gives {N} patches but MAE expects {self.num_patches}"
        
        # Random masking
        x_masked, ids_restore, ids_keep, mask = self.random_masking(x)
        N_visible = x_masked.size(1)
        
        # Add CLS token
        cls_token = self.encoder.cls_token.expand(B, -1, -1)
        x_with_cls = torch.cat([cls_token, x_masked], dim=1)
        
        # Get positional embeddings for visible patches
        # CRITICAL FIX: Properly handle batch dimension
        encoder_pos_embed = self.encoder.pos_embed[:, 1:, :]  # (1, N, C) - skip CLS
        
        # Expand to batch size for gathering
        encoder_pos_embed_batch = encoder_pos_embed.expand(B, -1, -1)  # (B, N, C)
        
        # Expand ids_keep for gathering
        ids_keep_expanded = ids_keep.unsqueeze(-1).expand(B, N_visible, C)  # (B, N_visible, C)
        
        # Gather visible positional embeddings
        pos_embed_visible = torch.gather(encoder_pos_embed_batch, 1, ids_keep_expanded)
        
        # Add CLS positional embedding
        cls_pos_embed = self.encoder.pos_embed[:, :1, :].expand(B, -1, -1)
        pos_embed_with_cls = torch.cat([cls_pos_embed, pos_embed_visible], dim=1)
        
        # Add positional embeddings
        x_with_cls = x_with_cls + pos_embed_with_cls
        x_with_cls = self.encoder.pos_drop(x_with_cls)
        
        # Encoder blocks
        for blk in self.encoder.blocks:
            x_with_cls = blk(x_with_cls)
        
        encoded = self.encoder.norm(x_with_cls)
        encoded = encoded[:, 1:, :]  # Remove CLS
        
        # Decode (rest remains the same)
        dec_visible = self.decoder_embed(encoded)
        
        mask_tokens = self.mask_token.expand(B, N - N_visible, -1)
        dec_mask = self.decoder_embed(mask_tokens)
        
        dec_all = torch.cat([dec_visible, dec_mask], dim=1)
        
        # Unshuffle
        dec_all = torch.gather(
            dec_all, 1,
            ids_restore.unsqueeze(-1).expand(-1, -1, dec_visible.size(2))
        )
        
        # Add decoder positional embeddings
        dec_all = dec_all + self.decoder_pos_embed
        
        # Decode
        decoded = self.decoder(dec_all)
        decoded = self.decoder_norm(decoded)
        pred = self.decoder_pred(decoded)
        
        return pred, mask, ids_restore
        
    def forward_classifier(self, imgs):
        B = imgs.size(0)
        x = self.encoder.patch_embed(imgs)
        cls_token = self.encoder.cls_token.expand(B, -1, -1)
        x = torch.cat([cls_token, x], dim=1)
        x = x + self.encoder.pos_embed[:, : x.size(1), :]
        x = self.encoder.pos_drop(x)
        for blk in self.encoder.blocks:
            x = blk(x)
        x = self.encoder.norm(x)
        cls_emb = x[:, 0, :]
        logits = self.head(cls_emb)
        return logits


    
    def convert_to_classifier(self, num_classes):
        """
        Convert MAE model to a classifier by:
        1. Removing decoder components
        2. Reinitializing positional embeddings and cls token  
        3. Adding a new classification head with proper initialization
        """
        print(f"\nConverting MAE to classifier...")
        
        # 1. Remove MAE decoder components
        decoder_attrs = [
            "decoder", "decoder_norm", "decoder_pred",
            "decoder_embed", "mask_token", "decoder_pos_embed"
        ]
        for attr in decoder_attrs:
            if hasattr(self, attr):
                delattr(self, attr)
                print(f"   Removed {attr}")

        # 2. Re-initialize CLS token with larger std to increase variance
        if hasattr(self.encoder, "cls_token"):
            nn.init.trunc_normal_(self.encoder.cls_token, std=0.05)
            print(f"   Reinitialized cls_token (std=0.05)")

        # 3. Re-initialize positional embedding
        if hasattr(self.encoder, "pos_embed"):
            nn.init.trunc_normal_(self.encoder.pos_embed, std=0.05)
            print(f"   Reinitialized pos_embed (std=0.05)")

        # 4. Replaced the encoder's existing head with a new classification head
        # Used LARGE initialization to break symmetry and ensure diverse predictions
        new_head = nn.Linear(self.encoder.embed_dim, num_classes)
        
        # Large weight initialization to amplify encoder differences
        nn.init.normal_(new_head.weight, mean=0.0, std=0.01)
        
        if new_head.bias is not None:
            # Initialize bias to account for class imbalance
            # With 80% negative class, logit ~ -1.4 gives prob ~ 0.20
            nn.init.constant_(new_head.bias, -1.4)
        
        # CRITICAL: Store head in BOTH places for compatibility
        self.head = new_head
        self.encoder.head = new_head
        
        # Ensure head is trainable
        for param in self.head.parameters():
            param.requires_grad = True
        
        print(f"\n   Created new classification head:")
        print(f"     Output classes: {num_classes}")
        print(f"     Input dim: {self.encoder.embed_dim}")
        print(f"     Parameters: {sum(p.numel() for p in self.head.parameters()):,}")
        print(f"     Weight init: std=0.01")
        print(f"     Bias init: -1.4")
        
        # Test the initial predictions to verify diversity
        with torch.no_grad():
            test_input = torch.randn(10, self.encoder.embed_dim) * 0.5
            test_logits = self.head(test_input)
            test_probs = torch.sigmoid(test_logits)
            
            print(f"\n  Initial head output test (10 random inputs):")
            print(f"     Logit range: [{test_logits.min().item():.3f}, {test_logits.max().item():.3f}]")
            print(f"     Logit std: {test_logits.std().item():.3f}")
            print(f"     Prob range: [{test_probs.min().item():.3f}, {test_probs.max().item():.3f}]")
            print(f"     Prob mean: {test_probs.mean().item():.3f}")
            
            if test_logits.std().item() < 0.2:
                print(f"      Warning: Initial logit std is low. May need larger init.")
        
        print(f"\n✓ Conversion complete")