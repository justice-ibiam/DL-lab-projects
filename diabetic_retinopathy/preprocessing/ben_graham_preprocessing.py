import numpy as np
import cv2
from  PIL import Image
 
def ben_graham_preprocess(pil_img, sigmaX=2, alpha=1.2, beta=-0.8, gamma=10, size=256):
    # Convert PIL to numpy
    img_np = np.array(pil_img).astype(np.float32)
    
    #Per-channel Graham processing
    for i in range(3):  # R, G, B channels
        channel = img_np[..., i]
        blur = cv2.GaussianBlur(channel, (5,5), sigmaX)  # small kernel for 256x256 images
        img_np[..., i] = np.clip(alpha * channel + beta * blur + gamma, 0, 255)
    
    #Convert back to PIL and resize
    img_processed = Image.fromarray(img_np.astype(np.uint8))
    img_processed = img_processed.resize((size, size))
    
    return img_processed

