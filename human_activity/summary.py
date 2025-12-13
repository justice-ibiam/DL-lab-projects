import time
import torch
import torch.nn as nn
import torch.optim as optim
import torchvision
from torchsummary import summary
from torchvision import datasets, transforms, models
from torch.utils.data import TensorDataset, DataLoader, random_split
import numpy as np
import matplotlib.pyplot as plt
from models import get_model
import hydra

@hydra.main(version_base=None, config_path='config', config_name='default.yaml')
def main(cfg):
    printsummary(cfg)


def printsummary(cfg):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    mdl = get_model(cfg)
    device = device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    mdl.to(device)
    summary(mdl, input_size=(3, 256, 256), batch_size=cfg.dataset.batch_size)
    opt = optim.RMSprop(mdl.parameters(), lr=cfg.lr)
    criterion = nn.CrossEntropyLoss()


if __name__ == '__main__':
    main()