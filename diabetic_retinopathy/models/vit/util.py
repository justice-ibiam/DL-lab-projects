from models.vit.vit import VisionTransformer
from models.vit.mae import MAE
import torch
import torch.nn as nn
from omegaconf import DictConfig
import omegaconf
import torch.serialization

def get_vit_model(cfg):
    encoder = VisionTransformer(
        img_size=cfg.dataset.image_size,
        patch_size=16,
        embed_dim=768,
        depth=12,
        num_heads=12,
        num_classes=1000,  # head is ignored for MAE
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
    # Register DictConfig as a safe global
    torch.serialization.add_safe_globals([DictConfig])

    # Load checkpoint
    # mae_state = torch.load(checkpoint_path, map_location=device)
    with torch.serialization.safe_globals([omegaconf.base.ContainerMetadata]):
        mae_state = torch.load(checkpoint_path, map_location=device, weights_only=False)

    # Extract encoder weights only
    encoder_state = {k.replace("encoder.", ""): v for k, v in mae_state.items() if k.startswith("encoder.")}
    missing, unexpected = model.encoder.load_state_dict(encoder_state, strict=False)
    print("Missing keys:", missing)
    print("Unexpected keys:", unexpected)

    # Dynamically get embedding dimension
    in_features = model.encoder.patch_embed.proj.weight.shape[0]  # [embed_dim, patch_dim]
    
    # Setup binary classification head
    model.head = nn.Linear(in_features, 1)
    nn.init.trunc_normal_(model.head.weight, std=0.02)
    if model.head.bias is not None:
        nn.init.zeros_(model.head.bias)


