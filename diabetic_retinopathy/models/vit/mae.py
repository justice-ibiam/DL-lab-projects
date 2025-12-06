import torch
import torch.nn as nn
import math

class MAE(nn.Module):
    def __init__(
        self,
        encoder,
        img_size=256,
        patch_size=16,
        encoder_dim=768,
        decoder_dim=256,
        decoder_depth=4,
        mask_ratio=0.75,
    ):
        super().__init__()
        self.encoder = encoder
        self.mask_ratio = mask_ratio
        self.patch_size = patch_size

        # number of patches (no cls)
        num_patches = (img_size // patch_size) ** 2
        self.num_patches = num_patches

        # mask token (encoder dim)
        self.mask_token = nn.Parameter(torch.zeros(1, 1, encoder_dim))

        # decoder components
        self.decoder_embed = nn.Linear(encoder_dim, decoder_dim)
        self.decoder_pos_embed = nn.Parameter(torch.zeros(1, num_patches, decoder_dim))

        decoder_layer = nn.TransformerEncoderLayer(
            d_model=decoder_dim,
            nhead=8,
            dim_feedforward=decoder_dim * 4,
            batch_first=True,
        )
        self.decoder = nn.TransformerEncoder(decoder_layer, num_layers=decoder_depth)

        self.decoder_norm = nn.LayerNorm(decoder_dim)

        patch_dim = patch_size * patch_size * 3
        self.decoder_pred = nn.Linear(decoder_dim, patch_dim)

        nn.init.trunc_normal_(self.mask_token, std=0.02)
        nn.init.trunc_normal_(self.decoder_pos_embed, std=0.02)

    def random_masking(self, x):
        B, N, D = x.shape
        noise = torch.rand(B, N, device=x.device)
        ids_shuffle = torch.argsort(noise, dim=1)
        ids_restore = torch.argsort(ids_shuffle, dim=1)
        len_keep = int(N * (1 - self.mask_ratio))
        ids_keep = ids_shuffle[:, :len_keep]

        mask = torch.ones(B, N, device=x.device, dtype=torch.long)
        mask.scatter_(1, ids_keep, 0)

        x_masked = torch.gather(x, 1, ids_keep.unsqueeze(-1).expand(-1, -1, D))
        return x_masked, ids_restore, ids_keep, mask


    def forward(self, imgs, train_mode="pretrain"):
        # 1. Patch embed
        x = self.encoder.patch_embed(imgs)  # (B, N, encoder_dim)
        B, N, C = x.shape

        # if train_mode == "finetune":
        #     # Simple pass through encoder + head for classification
        #     cls_token = self.encoder.cls_token.expand(B, -1, -1)
        #     x_with_cls = torch.cat([cls_token, x], dim=1)
        #     x_with_cls = x_with_cls + self.encoder.pos_embed[:, : N + 1, :]
        #     for blk in self.encoder.blocks:
        #         x_with_cls = blk(x_with_cls)
        #     x_encoded = self.encoder.norm(x_with_cls)
        #     cls_feat = x_encoded[:, 0, :]  # use cls token
        #     logits = self.head(cls_feat)
        #     return logits  # (B, num_classes or 1 for binary)
        
        # --- pretraining mode (original MAE) ---
        # 2. Masking
        x_masked, ids_restore, ids_keep, mask = self.random_masking(x)
        N_visible = x_masked.size(1)

        cls_token = self.encoder.cls_token.expand(B, -1, -1)
        x_with_cls = torch.cat([cls_token, x], dim=1)
        pos_embed = self.encoder.pos_embed[:, : N + 1, :]
        x_with_cls = x_with_cls + pos_embed

        ids_keep_with_cls = torch.cat(
            [torch.zeros(B, 1, dtype=torch.long, device=imgs.device),
            ids_keep + 1],
            dim=1
        )

        x_masked_with_cls = torch.gather(
            x_with_cls,
            1,
            ids_keep_with_cls.unsqueeze(-1).expand(-1, -1, C)
        )

        for blk in self.encoder.blocks:
            x_masked_with_cls = blk(x_masked_with_cls)
        encoded = self.encoder.norm(x_masked_with_cls)
        encoded = encoded[:, 1:, :]  # remove cls

        dec_visible = self.decoder_embed(encoded)
        dec_mask_tokens = self.decoder_embed(self.mask_token).expand(
            B, N - N_visible, dec_visible.size(2)
        )

        dec_all = torch.cat([dec_visible, dec_mask_tokens], dim=1)
        dec_all = torch.gather(
            dec_all,
            1,
            ids_restore.unsqueeze(-1).repeat(1, 1, dec_visible.size(2))
        )

        dec_all = dec_all + self.decoder_pos_embed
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
                print(f"  ✓ Removed {attr}")

        # 2. Re-initialize CLS token with larger std to increase variance
        if hasattr(self.encoder, "cls_token"):
            nn.init.trunc_normal_(self.encoder.cls_token, std=0.05)
            print(f"  ✓ Reinitialized cls_token (std=0.05)")

        # 3. Re-initialize positional embedding
        if hasattr(self.encoder, "pos_embed"):
            nn.init.trunc_normal_(self.encoder.pos_embed, std=0.05)
            print(f"  ✓ Reinitialized pos_embed (std=0.05)")

        # 4. Replace the encoder's existing head with a new classification head
        # Use LARGE initialization to break symmetry and ensure diverse predictions
        new_head = nn.Linear(self.encoder.embed_dim, num_classes)
        
        # Large weight initialization to amplify encoder differences
        nn.init.normal_(new_head.weight, mean=0.0, std=0.5)
        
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
        
        print(f"\n  ✓ Created new classification head:")
        print(f"     Output classes: {num_classes}")
        print(f"     Input dim: {self.encoder.embed_dim}")
        print(f"     Parameters: {sum(p.numel() for p in self.head.parameters()):,}")
        print(f"     Weight init: std=0.5")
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
                print(f"     ⚠️  Warning: Initial logit std is low. May need larger init.")
        
        print(f"\n✓ Conversion complete")