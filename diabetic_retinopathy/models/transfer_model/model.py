import torch
import torch.nn as nn
import torch.optim as optim
import torchvision
from torchsummary import summary
from torchvision import datasets, transforms, models
from torch.utils.data import TensorDataset, DataLoader, random_split
import numpy as np
import matplotlib.pyplot as plt
import torch.nn.functional as F

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
# Load pretrained MobileNetV2 from torchvision and use its feature extractor, depending on Pytorch version
try: 
    from torchvision.models import MobileNet_V2_Weights # version >=0.14
    base_model = models.mobilenet_v2(weights=MobileNet_V2_Weights.IMAGENET1K_V1)
except ImportError: #version <0.14
    base_model = models.mobilenet_v2(pretrained=True)
base_model_features = base_model.features # remove the classifier
base_model_features.to(device)

class TransferModel(nn.Module):
    def __init__(self):
        super(TransferModel, self).__init__()
        self.feature_extractor = base_model.features
        self.global_pool = nn.AdaptiveAvgPool2d((1, 1))
        self.dropout = nn.Dropout(p=0.25) #only for training -> remember to set model.train() or model.eval()
        self.classifier = nn.Linear(1280, 1) #labels 0 ... 4 -> 5 output features

    def forward(self, x):
        x = self.feature_extractor(x)
        x = self.global_pool(x)
        x = torch.flatten(x, 1)
        x = self.dropout(x)
        x = self.classifier(x)
        x = F.sigmoid(x)
        return x