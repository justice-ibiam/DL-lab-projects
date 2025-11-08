from .idrid.dataset import IDRID
from torch.utils.data import random_split, DataLoader
import torch
import os


def get_dataset(cfg, split='train'):
    if cfg.dataset.name == 'IDRID':
        dataset = IDRID(cfg, split)
    else:
        raise ValueError(f'Unknown dataset: {cfg.dataset.name}')

    # create an internal validation split from training data
    if split == 'train':
        train_size = int(0.8 * len(dataset))
        val_size = len(dataset) - train_size
        generator = torch.Generator().manual_seed(42)
        train_dataset, val_dataset = random_split(dataset, [train_size, val_size], generator=generator)
        dataloader = DataLoader(train_dataset, batch_size=cfg.dataset.batch_size, shuffle=True)
        return train_dataset, dataloader

    elif split == 'eval':       
        # Use validation part from train split
        full_train_dataset = IDRID(cfg, split='train')
        train_size = int(0.8 * len(full_train_dataset))
        val_size = len(full_train_dataset) - train_size
        generator = torch.Generator().manual_seed(42)
        _, val_dataset = random_split(full_train_dataset, [train_size, val_size], generator=generator)
        dataloader = DataLoader(val_dataset, batch_size=cfg.dataset.batch_size, shuffle=False)
        return val_dataset, dataloader

    elif split == 'test':
        dataloader = DataLoader(dataset, batch_size=cfg.dataset.batch_size, shuffle=False)
        return dataset, dataloader

