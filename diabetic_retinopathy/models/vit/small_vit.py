import torch
import torch.nn as nn
import torch.nn.functional as F
from functools import partial
import math


class ConvStem(nn.Module):
    """
    Convolutional stem to replace simple patch embedding.
    Better inductive bias for small datasets.
    
    Input: (B, 3, 256, 256)
    Output: (B, num_patches, embed_dim)
    """
    def __init__(self, img_size=256, embed_dim=384, in_chans=3):
        super().__init__()
        self.img_size = img_size
        self.embed_dim = embed_dim
        
        # Progressive downsampling: 256 -> 128 -> 64 -> 32
        self.conv1 = nn.Conv2d(in_chans, 48, kernel_size=3, stride=2, padding=1)
        self.bn1 = nn.BatchNorm2d(48)
        self.act1 = nn.GELU()
        
        self.conv2 = nn.Conv2d(48, 96, kernel_size=3, stride=2, padding=1)
        self.bn2 = nn.BatchNorm2d(96)
        self.act2 = nn.GELU()
        
        self.conv3 = nn.Conv2d(96, embed_dim, kernel_size=3, stride=2, padding=1)
        self.bn3 = nn.BatchNorm2d(embed_dim)
        self.act3 = nn.GELU()
        
        # Final grid size: 32x32 = 1024 patches
        self.grid_size = (32, 32)
        self.num_patches = 1024
        
    def forward(self, x):
        # x: (B, 3, 256, 256)
        x = self.act1(self.bn1(self.conv1(x)))  # (B, 48, 128, 128)
        x = self.act2(self.bn2(self.conv2(x)))  # (B, 96, 64, 64)
        x = self.act3(self.bn3(self.conv3(x)))  # (B, 384, 32, 32)
        
        # Flatten to sequence: (B, 384, 32, 32) -> (B, 1024, 384)
        B, C, H, W = x.shape
        x = x.flatten(2).transpose(1, 2)
        return x


class PatchEmbed(nn.Module):
    """
    Standard patch embedding (kept for compatibility).
    Can switch between ConvStem and PatchEmbed.
    """
    def __init__(self, img_size=256, patch_size=16, in_chans=3, embed_dim=384):
        super().__init__()
        assert img_size % patch_size == 0
        self.img_size = img_size
        self.patch_size = patch_size
        self.grid_size = (img_size // patch_size, img_size // patch_size)
        self.num_patches = self.grid_size[0] * self.grid_size[1]
        self.proj = nn.Conv2d(in_chans, embed_dim, kernel_size=patch_size, stride=patch_size)

    def forward(self, x):
        x = self.proj(x)
        x = x.flatten(2).transpose(1, 2)
        return x


class MLP(nn.Module):
    """MLP with GELU activation and dropout."""
    def __init__(self, in_dim, hidden_dim, out_dim, drop=0.0):
        super().__init__()
        self.fc1 = nn.Linear(in_dim, hidden_dim)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(hidden_dim, out_dim)
        self.drop = nn.Dropout(drop)

    def forward(self, x):
        x = self.fc1(x)
        x = self.act(x)
        x = self.drop(x)
        x = self.fc2(x)
        x = self.drop(x)
        return x


class DropPath(nn.Module):
    """Stochastic depth (drop entire residual blocks)."""
    def __init__(self, drop_prob=0.0):
        super().__init__()
        self.drop_prob = float(drop_prob)

    def forward(self, x):
        if self.drop_prob == 0.0 or not self.training:
            return x
        keep_prob = 1 - self.drop_prob
        shape = (x.shape[0],) + (1,) * (x.ndim - 1)
        random_tensor = keep_prob + torch.rand(shape, dtype=x.dtype, device=x.device)
        random_tensor.floor_()
        return x.div(keep_prob) * random_tensor


class TransformerBlock(nn.Module):
    """
    Transformer block with LayerScale for training stability.
    
    LayerScale helps with training from scratch by preventing
    early layer collapse.
    """
    def __init__(self, embed_dim, num_heads, mlp_ratio=3.0, qkv_bias=True, 
                 drop=0.0, attn_drop=0.0, drop_path=0.0, layer_scale_init=1e-4):
        super().__init__()
        self.norm1 = nn.LayerNorm(embed_dim, eps=1e-6)
        self.attn = nn.MultiheadAttention(
            embed_dim, num_heads, dropout=attn_drop, 
            bias=qkv_bias, batch_first=True
        )
        self.drop_path = DropPath(drop_path) if drop_path > 0.0 else nn.Identity()
        
        self.norm2 = nn.LayerNorm(embed_dim, eps=1e-6)
        hidden_dim = int(embed_dim * mlp_ratio)
        self.mlp = MLP(embed_dim, hidden_dim, embed_dim, drop=drop)
        
        # LayerScale: learnable scaling factors
        self.gamma_1 = nn.Parameter(layer_scale_init * torch.ones(embed_dim))
        self.gamma_2 = nn.Parameter(layer_scale_init * torch.ones(embed_dim))

    def forward(self, x):
        # Attention with LayerScale
        x_attn, _ = self.attn(self.norm1(x), self.norm1(x), self.norm1(x), need_weights=False)
        x = x + self.drop_path(self.gamma_1 * x_attn)
        
        # MLP with LayerScale
        x = x + self.drop_path(self.gamma_2 * self.mlp(self.norm2(x)))
        return x


class SmallVisionTransformer(nn.Module):
    """
    Small ViT optimized for training from scratch on small datasets (~35k images).
    
    Key differences from standard ViT:
    - Smaller: 384 dim, 6 layers, 6 heads (~22M params vs 86M)
    - ConvStem option for better inductive bias
    - LayerScale for training stability
    - Lower MLP ratio (3.0 vs 4.0)
    - Stochastic depth for regularization
    - Enhanced classification head
    """
    def __init__(self,
                 img_size=256,
                 patch_size=16,
                 in_chans=3,
                 num_classes=0,
                 embed_dim=384,
                 depth=6,
                 num_heads=6,
                 mlp_ratio=3.0,
                 qkv_bias=True,
                 drop_rate=0.0,
                 attn_drop_rate=0.0,
                 drop_path_rate=0.1,
                 layer_scale_init=1e-4,
                 use_conv_stem=True):
        super().__init__()
        
        self.num_classes = num_classes
        self.embed_dim = embed_dim
        self.use_conv_stem = use_conv_stem
        
        # Patch embedding: choose between ConvStem or standard
        if use_conv_stem:
            self.patch_embed = ConvStem(img_size=img_size, embed_dim=embed_dim, in_chans=in_chans)
        else:
            self.patch_embed = PatchEmbed(img_size=img_size, patch_size=patch_size, 
                                         in_chans=in_chans, embed_dim=embed_dim)
        
        num_patches = self.patch_embed.num_patches
        
        # CLS token
        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        
        # Positional embeddings
        self.pos_embed = nn.Parameter(torch.zeros(1, 1 + num_patches, embed_dim))
        self.pos_drop = nn.Dropout(p=drop_rate)
        
        # Stochastic depth: linearly increasing drop path rates
        dpr = [x.item() for x in torch.linspace(0, drop_path_rate, depth)]
        
        # Transformer blocks with LayerScale
        self.blocks = nn.ModuleList([
            TransformerBlock(
                embed_dim=embed_dim, 
                num_heads=num_heads, 
                mlp_ratio=mlp_ratio,
                qkv_bias=qkv_bias, 
                drop=drop_rate, 
                attn_drop=attn_drop_rate, 
                drop_path=dpr[i],
                layer_scale_init=layer_scale_init
            )
            for i in range(depth)
        ])
        
        self.norm = nn.LayerNorm(embed_dim, eps=1e-6)
        
        # Enhanced classification head (small MLP instead of just linear)
        self.head = nn.Sequential(
            nn.LayerNorm(embed_dim),
            nn.Linear(embed_dim, embed_dim // 2),
            nn.GELU(),
            nn.Dropout(drop_rate),
            nn.Linear(embed_dim // 2, num_classes)
        )
        
        self._init_weights()
        
    def _init_weights(self):
        """Initialize weights properly for training from scratch."""
        # Positional embeddings and CLS token
        nn.init.trunc_normal_(self.pos_embed, std=0.02)
        nn.init.trunc_normal_(self.cls_token, std=0.02)
        
        # Head initialization
        for m in self.head.modules():
            if isinstance(m, nn.Linear):
                nn.init.trunc_normal_(m.weight, std=0.02)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
        
        # Special init for final layer bias (class imbalance)
        # -1.0 gives ~27% positive probability (adjust based on your data)
        if isinstance(self.head[-1], nn.Linear):
            nn.init.constant_(self.head[-1].bias, -1.0)
        
        # ConvStem or PatchEmbed initialization
        if self.use_conv_stem:
            for m in self.patch_embed.modules():
                if isinstance(m, nn.Conv2d):
                    nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                    if m.bias is not None:
                        nn.init.zeros_(m.bias)
                elif isinstance(m, nn.BatchNorm2d):
                    nn.init.ones_(m.weight)
                    nn.init.zeros_(m.bias)
        else:
            nn.init.xavier_uniform_(self.patch_embed.proj.weight)
            if self.patch_embed.proj.bias is not None:
                nn.init.zeros_(self.patch_embed.proj.bias)
    
    def forward(self, x):
        """
        Args:
            x: (B, C, H, W) - Input images
        Returns:
            logits: (B, num_classes) - Class predictions
        """
        B = x.shape[0]
        
        # Patch embedding
        x = self.patch_embed(x)  # (B, num_patches, embed_dim)
        
        # Add CLS token
        cls_tokens = self.cls_token.expand(B, -1, -1)
        x = torch.cat((cls_tokens, x), dim=1)  # (B, 1 + num_patches, embed_dim)
        
        # Add positional embedding
        x = x + self.pos_embed
        x = self.pos_drop(x)
        
        # Transformer blocks
        for blk in self.blocks:
            x = blk(x)
        
        # Final norm
        x = self.norm(x)
        
        # Extract CLS token and pass through head
        cls = x[:, 0]
        logits = self.head(cls)
        
        return logits
    
    def get_num_params(self):
        """Count total and trainable parameters."""
        total = sum(p.numel() for p in self.parameters())
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        return total, trainable

