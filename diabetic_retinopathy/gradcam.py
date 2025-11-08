import os
import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt
from datasets import get_dataset
import hydra
import numpy as np
from models import get_model

@hydra.main(version_base=None, config_path="config", config_name="default.yaml")
def gradcam(cfg):
    # for output in right terminal
    os.chdir(hydra.utils.get_original_cwd())

    # device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Device:", device)

    # dataset
    train_dataset, _ = get_dataset(cfg, split="train")
    image, label = train_dataset[0]
    print(f"Loaded first image, label: {label}")

    # denormalisation
    if isinstance(image, torch.Tensor):
        mean = torch.tensor([0.485, 0.456, 0.406])
        std  = torch.tensor([0.229, 0.224, 0.225])
        image_denorm = image * std[:, None, None] + mean[:, None, None]
        image_denorm = image_denorm.clamp(0, 1)
        input_tensor = image.unsqueeze(0).to(device)  
    else:
        raise ValueError("Image is not a tensor!")

    # Model
    ckpt_path = "checkpoints/ckpt_best_epoch42.pt" #put into yaml file or give as an argument to gradcam() later, just trying to make it work first
    checkpoint = torch.load(ckpt_path, map_location=device, weights_only=False)
    model = get_model(cfg).to(device)
    model.load_state_dict(checkpoint["model_state"])
    model.eval()

    # Hooks
    activations = None
    gradients = None

    def forward_hook(module, input, output):
        nonlocal activations
        activations = output

    def backward_hook(module, grad_input, grad_output):
        nonlocal gradients
        gradients = grad_output[0]

    # last concolutional layer
    target_layer = model.conv_layers[-1].conv_2
    target_layer.register_forward_hook(forward_hook)
    target_layer.register_backward_hook(backward_hook)

    # forward pass
   
    output = model(input_tensor)
    print("Output shape:", output.shape)
    pred_class = output#.argmax(dim=1).item()
    score = output[0]#, pred_class]
    pred_value = score.item()
    print("Predicted value:", pred_value)

    # backward pass
    model.zero_grad()
    score.backward() 

    # gradcam-heatmap
    pooled_gradients = torch.mean(gradients, dim=[0, 2, 3])
    cam = torch.zeros(activations.shape[2:], dtype=torch.float32).to(device)

    for i, w in enumerate(pooled_gradients):
        cam += w * activations[0, i, :, :]

    cam = F.relu(cam)
    cam = cam - cam.min()
    cam = cam / cam.max()
    cam = cam.cpu().detach().numpy()

    img_np = image_denorm.permute(1, 2, 0).cpu().numpy()
    img_np = (img_np - img_np.min()) / (img_np.max() - img_np.min())
    plt.imshow(img_np)
    plt.imshow(cam, cmap="jet", alpha=0.5)
    plt.axis("off")
    plt.title(f"Grad-CAM: class {pred_value}")

    # save output
    output_file = "gradcam_output.png"
    plt.savefig(output_file, bbox_inches="tight", pad_inches=0)
    print(f"Grad-CAM saved as {output_file}")

    plt.show()

if __name__ == '__main__':
    gradcam()