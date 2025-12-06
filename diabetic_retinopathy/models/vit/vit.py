import torch
import torch.nn as nn
import torch.nn.functional as F
from functools import partial


class PatchEmbed(nn.Module):
    """Image -> Patch embeddings using a conv layer for speed & clarity.

    Input shapes:
      x: (B, C, H, W)
    Output shapes:
      patches: (B, N_patches, embed_dim)
    """
    def __init__(self, img_size=256, patch_size=16, in_chans=3, embed_dim=768):
        super().__init__()
        assert img_size % patch_size == 0, "img_size must be divisible by patch_size"
        self.img_size = img_size
        self.patch_size = patch_size
        self.grid_size = (img_size // patch_size, img_size // patch_size)
        self.num_patches = self.grid_size[0] * self.grid_size[1]

        # Use conv2d to extract patches and linearly project to embed_dim
        # kernel_size = patch_size, stride = patch_size => non-overlapping patches
        self.proj = nn.Conv2d(in_chans, embed_dim, kernel_size=patch_size, stride=patch_size)

    def forward(self, x):
        # x: (B, C, H, W) -> proj -> (B, embed_dim, H/patch, W/patch)
        x = self.proj(x)
        B, E, H_p, W_p = x.shape
        # flatten patches and transpose -> (B, N_patches, embed_dim)
        x = x.flatten(2).transpose(1, 2)
        return x
    
    def unpatchify(self, x):
        """
        x: (B, N, patch_dim)  # N = num_patches, patch_dim = C * patch_size * patch_size
        returns: (B, C, H, W)
        """
        B, N, patch_dim = x.shape
        C = self.proj.in_channels
        p = self.patch_size
        H = W = self.img_size
        h = H // p
        w = W // p
        x = x.reshape(B, h, w, C, p, p)   # (B, H//p, W//p, C, p, p)
        x = x.permute(0, 3, 1, 4, 2, 5)   # (B, C, H//p, p, W//p, p)
        x = x.reshape(B, C, H, W)         # (B, C, H, W)
        return x


class MLP(nn.Module):
    """Simple MLP used inside Transformer block."""
    def __init__(self, in_dim, hidden_dim, out_dim, drop=0.0, act=nn.GELU):
        super().__init__()
        self.fc1 = nn.Linear(in_dim, hidden_dim)
        self.act = act()
        self.fc2 = nn.Linear(hidden_dim, out_dim)
        self.drop = nn.Dropout(drop)

    def forward(self, x):
        x = self.fc1(x)
        x = self.act(x)
        x = self.drop(x)
        x = self.fc2(x)
        x = self.drop(x)
        return x


class TransformerBlock(nn.Module):
    """Single Transformer encoder block (pre-norm style).

    Input: (B, N, embed_dim)
    Output: (B, N, embed_dim)
    """
    def __init__(self, embed_dim, num_heads, mlp_ratio=4.0, qkv_bias=True, drop=0.0, attn_drop=0.0, drop_path=0.0):
        super().__init__()
        self.norm1 = nn.LayerNorm(embed_dim, eps=1e-6)
        self.attn = nn.MultiheadAttention(embed_dim, num_heads, dropout=attn_drop, bias=qkv_bias, batch_first=True)
        self.drop_path = nn.Identity() if drop_path == 0.0 else DropPath(drop_path)
        self.norm2 = nn.LayerNorm(embed_dim, eps=1e-6)
        hidden_dim = int(embed_dim * mlp_ratio)
        self.mlp = MLP(embed_dim, hidden_dim, embed_dim, drop=drop)

    def forward(self, x):
        # x: (B, N, E)
        # Self-attention expects (B, N, E) when batch_first=True
        x_res = x
        x = self.norm1(x)
        # MultiheadAttention returns (B, N, E)
        x_attn, _ = self.attn(x, x, x, need_weights=False)
        x = x_res + self.drop_path(x_attn)

        x_res = x
        x = self.norm2(x)
        x = x_res + self.drop_path(self.mlp(x))
        return x


# Simple DropPath (stochastic depth) implementation
class DropPath(nn.Module):
    def __init__(self, drop_prob=0.0):
        super().__init__()
        self.drop_prob = float(drop_prob)

    def forward(self, x):
        if self.drop_prob == 0.0 or not self.training:
            return x
        keep_prob = 1 - self.drop_prob
        # x shape: (B, N, E)
        shape = (x.shape[0],) + (1,) * (x.ndim - 1)
        random_tensor = keep_prob + torch.rand(shape, dtype=x.dtype, device=x.device)
        random_tensor.floor_()
        return x.div(keep_prob) * random_tensor


class VisionTransformer(nn.Module):
    def __init__(self,
                 img_size=256,
                 patch_size=16,
                 in_chans=3,
                 num_classes=1000,
                 embed_dim=768,
                 depth=12,
                 num_heads=12,
                 mlp_ratio=4.0,
                 qkv_bias=True,
                 representation_size=None,
                 drop_rate=0.0,
                 attn_drop_rate=0.0,
                 drop_path_rate=0.0):
        super().__init__()

        # Patch embedding module
        self.patch_embed = PatchEmbed(img_size=img_size, patch_size=patch_size,
                                      in_chans=in_chans, embed_dim=embed_dim)
        self.embed_dim = embed_dim
        num_patches = self.patch_embed.num_patches

        # Class token: a learned embedding that summarizes the image
        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))

        # Positional embeddings for [cls_token] + patches
        self.pos_embed = nn.Parameter(torch.zeros(1, 1 + num_patches, embed_dim))
        self.pos_drop = nn.Dropout(p=drop_rate)

        # Build transformer blocks
        dpr = [x.item() for x in torch.linspace(0, drop_path_rate, depth)] 
        self.blocks = nn.ModuleList([
            TransformerBlock(embed_dim=embed_dim, num_heads=num_heads, mlp_ratio=mlp_ratio,
                             qkv_bias=qkv_bias, drop=drop_rate, attn_drop=attn_drop_rate, drop_path=dpr[i])
            for i in range(depth)
        ])
        self.norm = nn.LayerNorm(embed_dim, eps=1e-6)

        # Representation / Head
        self.representation_size = representation_size
        if representation_size and representation_size > 0:
            self.pre_logits = nn.Sequential(nn.Linear(embed_dim, representation_size), nn.Tanh())
            head_in = representation_size
        else:
            self.pre_logits = nn.Identity()
            head_in = embed_dim

        self.head = nn.Linear(head_in, num_classes)

        # Initialize weights
        self._init_weights()

    def _init_weights(self):
        nn.init.trunc_normal_(self.pos_embed, std=0.02)
        nn.init.trunc_normal_(self.cls_token, std=0.02)
        # Initialize head to small values
        nn.init.trunc_normal_(self.head.weight, std=0.02)
        nn.init.zeros_(self.head.bias)

        # Patch embed conv init
        nn.init.xavier_uniform_(self.patch_embed.proj.weight)
        if self.patch_embed.proj.bias is not None:
            nn.init.zeros_(self.patch_embed.proj.bias)

    def forward(self, x):
        """
        Args:
          x: (B, C, H, W)
        Returns:
          logits: (B, num_classes)
        """
        B = x.shape[0]
        x = self.patch_embed(x)             
        # prepend class token: expand cls_token for batch
        cls_tokens = self.cls_token.expand(B, -1, -1) 
        x = torch.cat((cls_tokens, x), dim=1)          
        # add positional embedding
        x = x + self.pos_embed                        
        x = self.pos_drop(x)

        # Transformer blocks
        for blk in self.blocks:
            x = blk(x)

        x = self.norm(x)          
        cls = x[:, 0]              
        pre_logits = self.pre_logits(cls)  
        logits = self.head(pre_logits)    
        return logits
