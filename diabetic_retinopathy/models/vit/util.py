from models.vit.vit import VisionTransformer
from models.vit.small_vit import SmallVisionTransformer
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
    encoder = SmallVisionTransformer(
        img_size=cfg.dataset.image_size,
        patch_size=16,
        in_chans=3,
        num_classes=1,
        embed_dim=384,
        depth=6,
        num_heads=6,
        mlp_ratio=3.0,
        qkv_bias=True,
        drop_rate=cfg.model.dropout_rate,
        attn_drop_rate=cfg.model.dropout_rate,
        drop_path_rate=0.1,
        layer_scale_init=1e-4,
        use_conv_stem=True
    )

    mae = MAE(
        encoder=encoder,
        img_size=cfg.dataset.image_size,
        encoder_dim=384,
        mask_ratio=0.75,
        decoder_dim=256,
        decoder_depth=4
    )

    total_params = sum(p.numel() for p in mae.parameters())
    encoder_params = sum(p.numel() for p in encoder.parameters())
    decoder_params = total_params - encoder_params
    
    print(f"\n✓ MAE Model Created:")
    print(f"  Total parameters: {total_params:,}")
    print(f"  Encoder: {encoder_params:,}")
    print(f"  Decoder: {decoder_params:,}")
    
    
    return mae


def get_mae_checkpoint(model, device, checkpoint_path='checkpoints/mae_pretrained.pt'):
    """
    Load pretrained MAE weights into the encoder.
    Does NOT convert to classifier - that happens in main.py
    """
    print(f"\nLoading MAE checkpoint from: {checkpoint_path}")
    
    # Register safe globals for loading
    torch.serialization.add_safe_globals([DictConfig])

    # # Load checkpoint
    # with torch.serialization.safe_globals([omegaconf.base.ContainerMetadata]):
    #     mae_state = torch.load(checkpoint_path, map_location=device, weights_only=False)

    # # Extract encoder weights only (removes decoder, mask_token, etc.)
    # encoder_state = {
    #     k.replace("encoder.", ""): v 
    #     for k, v in mae_state.items() 
    #     if k.startswith("encoder.")
    # }
    
    # # Load into encoder
    # missing, unexpected = model.encoder.load_state_dict(encoder_state, strict=False)
    # print(f"Missing keys: {missing}")
    # print(f"Unexpected keys: {unexpected}")
    
    # # CRITICAL: Set all parameters to trainable
    # # The checkpoint might have frozen some params
    # for param in model.parameters():
    #     param.requires_grad = True
    
    # # Verify all params are trainable
    # total_params = sum(p.numel() for p in model.parameters())
    # trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    
    # print(f"After loading checkpoint:")
    # print(f"  Total params: {total_params:,}")
    # print(f"  Trainable params: {trainable_params:,}")
    
    # if trainable_params != total_params:
    #     print(f"    WARNING: Some parameters are frozen!")
    #     print(f"     Forcing all parameters to be trainable...")
    #     for param in model.parameters():
    #         param.requires_grad = True
    
    # print("✓ MAE checkpoint loaded successfully\n")

    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    mae_state = checkpoint['model_state_dict']
    
    # Extract ONLY encoder weights (remove 'encoder.' prefix if needed)
    encoder_state = {}
    for key, value in mae_state.items():
        # Skip decoder components
        if key.startswith('decoder') or key in ['mask_token', 'decoder_pos_embed']:
            continue
        
        # Handle both 'encoder.xxx' and 'xxx' formats
        if key.startswith('encoder.'):
            new_key = key[8:]  # Remove 'encoder.' prefix
            encoder_state[f'encoder.{new_key}'] = value
        else:
            encoder_state[f'encoder.{key}'] = value
    
    # Load into model (strict=False to allow missing head)
    missing, unexpected = model.load_state_dict(encoder_state, strict=False)
    
    print(f"Loaded {len(encoder_state)} encoder parameters")
    print(f"Missing (expected - head only): {len([k for k in missing if 'head' in k])}")
    print(f"Missing (unexpected): {[k for k in missing if 'head' not in k][:10]}")
    
    # return model
