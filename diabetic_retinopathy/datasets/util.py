from .idrid.dataset import IDRID
from torch.utils.data import random_split, DataLoader
import torch


def get_dataset(cfg, split='train'):
    if cfg.dataset.name == 'IDRID':
        dataset = IDRID(cfg, split)
    elif cfg.dataset.name == 'EyePACS':
        # TODO:
        raise NotImplementedError
    else:
        raise ValueError(f'Dataset "{cfg.dataset.name}" unknown')
    
    if split in ['train', 'eval']:
        train_size = int(0.8*len(dataset))
        val_size = len(dataset) - train_size
        generator = torch.Generator().manual_seed(42) 
        train_dataset, val_dataset = random_split(dataset, [train_size, val_size], generator=generator) 

        if split == 'train':
            dataset = train_dataset
            shuffle = True
        else:
            dataset = val_dataset
            shuffle = False
    else:
        shuffle = False
    

    dataloader = DataLoader(dataset, batch_size=cfg.dataset.batch_size, shuffle=shuffle)
   

    return dataset, dataloader
