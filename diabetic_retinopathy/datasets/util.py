from .idrid.dataset import IDRID
from torch.utils.data import random_split, DataLoader
import torch

def get_dataset(cfg, split='train', class_filter = None):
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
    
        # Optional: Filter by class
    # ----------------------------
    if class_filter is not None:
        print(f"Filtering split='{split}' for class {class_filter}")

        indices = []

        # If dataset is already a Subset -> extract correct base dataset + subset indices
        if isinstance(dataset, torch.utils.data.Subset):
            base_dataset = dataset.dataset
            subset_indices = dataset.indices
        else:
            base_dataset = dataset
            subset_indices = range(len(dataset))

        for idx in subset_indices:
            _, label = base_dataset[idx]
            if int(label) == class_filter:
                indices.append(idx)

        dataset = torch.utils.data.Subset(base_dataset, indices)
    

    dataloader = DataLoader(dataset, batch_size=cfg.dataset.batch_size, shuffle=shuffle)
   

    return dataset, dataloader
