import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt
from datasets import get_dataset

class GradCAM:
    def __init__(self, cfg, model, device, input_tensor):
        self.cfg = cfg
        self.model = model
        self.device = device
        self.input_tensor = input_tensor.to(device)
        self.activations = None
        self.gradients = None
        self.pred_value = None
    
    def forward_hook(self, module, input, output):
        self.activations = output

    def backward_hook(self, module, grad_input, grad_output):
        self.gradients = grad_output[0]

    def compute_cam(self):
        # last concolutional layer
        if self.cfg.model.name == 'BasicCNN':
            target_layer = self.model.conv_layers[-1].conv_2
        elif self.cfg.model.name=='OwnCNN':
            target_layer = self.model.conv_layers[-1].conv_2
        elif self.cfg.model.name == 'resnet50':
            target_layer = self.model.layer4[-1].conv3
        elif self.cfg.model.name=='densenet121':
            target_layer = self.model.features.denseblock4
        elif self.cfg.model.name=='efficientnet_b0':
            target_layer = self.model.features[-1] 
        else: 
            raise ValueError(f'Model "{self.cfg.model.name}" unknown')

        target_layer.register_forward_hook(self.forward_hook)
        target_layer.register_backward_hook(self.backward_hook)

        # forward pass
   
        output = self.model(self.input_tensor)
        print("Output shape:", output.shape)
        pred_class = 1 if output>0 else 0#.argmax(dim=1).item()
        score = output[0]#, pred_class]
        pred_value = score.item() * 4 #*4 because labels were scaled down in training
        print("Predicted value:", pred_class)

        # backward pass
        self.model.zero_grad()
        score.backward() 

        # gradcam-heatmap
        pooled_gradients = torch.mean(self.gradients, dim=[0, 2, 3])
        cam = torch.zeros(self.activations.shape[2:], dtype=torch.float32).to(self.device)
    

        for i, w in enumerate(pooled_gradients):
            cam += w * self.activations[0, i, :, :]

        cam = F.relu(cam)
        cam = cam - cam.min()
        cam = cam / cam.max()
        cam = cam.unsqueeze(0).unsqueeze(0)
        cam = F.interpolate(cam, size=self.input_tensor.shape[2:], mode = 'bilinear')
        cam = cam.squeeze(0).squeeze(0)
        cam = cam.cpu().detach().numpy()
        return cam, pred_class    
    
    
