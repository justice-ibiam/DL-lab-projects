from .Hapt.dataset import HAPT
from torch.utils.data import random_split, DataLoader, ConcatDataset, Subset, WeightedRandomSampler
import torch
from torch.utils.data import DataLoader



def get_dataset(cfg, split='train', target_per_class=300):
    if cfg.dataset.name == "HAPT":
        dataset = HAPT(cfg, split=split)
        shuffle = True if split=="train" else False
        dataloader = DataLoader(dataset,
                                batch_size=cfg.dataset.batch_size,
                                shuffle=shuffle,
                                sampler=None)
    else:
        print("No dataset selected")
        exit()
    return dataset, dataloader
    

