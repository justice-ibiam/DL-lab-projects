from .hapt import HAPT
import torch
from torch.utils.data import DataLoader



def get_dataset(cfg, split='train'):
    if cfg.dataset.name == "hapt":
        dataset, dataloader = get_hapt_dataset(cfg, split = split)
        return dataset, dataloader
    else:
        raise ValueError("dataset name incorrect or missing")

def get_hapt_dataset(cfg, split='train'):
    mean = torch.tensor([ 0.82158923, -0.02320046, 0.05829618,  0.02501306, -0.00979447, -0.00818309])
    std = torch.tensor([0.3909367,  0.3868384,  0.35553512, 0.5881225,  0.45707,    0.35131472])
    transform = lambda x: (x - mean)/std
    dataset = HAPT(cfg, split, transform=transform)
    shuffle = split == 'train'
    dataloader = DataLoader(dataset,batch_size=cfg.dataset.batch_size, shuffle=shuffle)

    return dataset, dataloader

