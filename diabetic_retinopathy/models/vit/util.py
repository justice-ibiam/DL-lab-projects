from models.vit.vit import VisionTransformer
from models.vit.mae import MAE
import torch
import torch.nn as nn
from omegaconf import DictConfig
import omegaconf
import torch.serialization


def get_vit_model(cfg):
    """
    Create MAE model with ViT encoder.
    Does NOT load checkpoint or convert to classifier - that happens in main.py
    """
    encoder = VisionTransformer(
        img_size=cfg.dataset.image_size,
        patch_size=16,
        embed_dim=768,
        depth=12,
        num_heads=12,
        num_classes=1000,  # Placeholder, will be replaced
        drop_rate=cfg.model.dropout_rate
    )

    mae = MAE(
        encoder=encoder,
        img_size=cfg.dataset.image_size,
        patch_size=16,
        mask_ratio=0.75,
        decoder_dim=256,
        decoder_depth=4
    )
    
    return mae


def get_mae_checkpoint(model, device, checkpoint_path='checkpoints/mae_pretrained.pt'):
    """
    Load pretrained MAE weights into the encoder.
    Does NOT convert to classifier - that happens in main.py
    """
    print(f"\nLoading MAE checkpoint from: {checkpoint_path}")
    
    # Register safe globals for loading
    torch.serialization.add_safe_globals([DictConfig])

    # Load checkpoint
    with torch.serialization.safe_globals([omegaconf.base.ContainerMetadata]):
        mae_state = torch.load(checkpoint_path, map_location=device, weights_only=False)

    # Extract encoder weights only (removes decoder, mask_token, etc.)
    encoder_state = {
        k.replace("encoder.", ""): v 
        for k, v in mae_state.items() 
        if k.startswith("encoder.")
    }
    
    # Load into encoder
    missing, unexpected = model.encoder.load_state_dict(encoder_state, strict=False)
    print(f"Missing keys: {missing}")
    print(f"Unexpected keys: {unexpected}")
    
    # CRITICAL: Set all parameters to trainable
    # The checkpoint might have frozen some params
    for param in model.parameters():
        param.requires_grad = True
    
    # Verify all params are trainable
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    
    print(f"After loading checkpoint:")
    print(f"  Total params: {total_params:,}")
    print(f"  Trainable params: {trainable_params:,}")
    
    if trainable_params != total_params:
        print(f"  ⚠️  WARNING: Some parameters are frozen!")
        print(f"     Forcing all parameters to be trainable...")
        for param in model.parameters():
            param.requires_grad = True
    
    print("✓ MAE checkpoint loaded successfully\n")