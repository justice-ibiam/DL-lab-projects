import torch
import torch.nn.functional as F
from PIL import Image
import numpy as np


def ben_graham_preprocess_torch(
        pil_img,
        sigma=2,
        alpha=1.2,
        beta=-0.8,
        gamma=10,
        size=256,
        device="cpu"):

    # Convert PIL → Tensor (C, H, W), float32, 0–255
    img = torch.from_numpy(np.array(pil_img)).float().to(device)
    img = img.permute(2, 0, 1).unsqueeze(0)   # (1, 3, H, W)

    # ---- Gaussian Blur Kernel ----
    # kernel size = 5 (like your cv2 version)
    k = 5
    coords = torch.arange(k, dtype=torch.float32, device=device) - (k - 1) / 2
    xx, yy = torch.meshgrid(coords, coords, indexing="ij")
    kernel = torch.exp(-(xx**2 + yy**2) / (2 * sigma**2))
    kernel = kernel / kernel.sum()

    # Make kernel shape (3, 1, k, k) to apply per-channel
    kernel = kernel.expand(3, 1, k, k)

    # Apply Gaussian Blur
    blurred = F.conv2d(img, kernel, padding=k//2, groups=3)

    # ---- Graham formula ----
    processed = alpha * img + beta * blurred + gamma
    processed = torch.clamp(processed, 0, 255)

    # Back to PIL format
    processed = processed.squeeze(0).permute(1, 2, 0).cpu().numpy().astype(np.uint8)
    processed = Image.fromarray(processed)

    # Resize
    processed = processed.resize((size, size))

    return processed

