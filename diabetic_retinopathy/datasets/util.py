from .idrid.dataset import IDRID
from torch.utils.data import random_split, DataLoader, ConcatDataset, Subset, WeightedRandomSampler
import torch
from torchvision import transforms



def get_dataset(cfg, split='train', target_per_class=300):
    """
    Returns dataset and dataloader with class balancing using WeightedRandomSampler.
    Uses the transforms defined in the IDRID Dataset class.
    """

    if cfg.dataset == "IDRID":
        dataset, dataloader, pos_weight = get_idrid_dataset(cfg,split=split)
        return dataset, dataloader, pos_weight
    elif cfg.dataset == "eyepacs":
        dataset, dataloader, pos_weight = get_eyepacs_dataset(cfg, split=split)
    return dataset, dataloader, pos_weight  


def get_idrid_dataset(cfg,split):
    dataset = IDRID(cfg, split=None)
    pos_weight = None

    if split in ['train', 'eval']:
        # Split train/val 80/20
        train_size = int(0.8 * len(dataset))
        val_size = len(dataset) - train_size
        generator = torch.Generator().manual_seed(42)
        train_dataset, val_dataset = random_split(dataset, [train_size, val_size], generator=generator)

        if split == 'train':
            dataset = train_dataset
            # Compute class weights for WeightedRandomSampler
            labels = torch.tensor([train_dataset.dataset[i][1] for i in train_dataset.indices])
            class_counts = torch.bincount(labels.long())
            class_weights = 1.0 / class_counts.float()
            pos_weight = class_counts[0]/class_counts[1]
            sample_weights = class_weights[labels.long()]
            sampler = WeightedRandomSampler(weights=sample_weights,
                                            num_samples=len(sample_weights),
                                            replacement=True)
            shuffle = False  # sampler handles shuffling
        else:
            dataset = val_dataset
            sampler = None
            shuffle = False
    else:
        # Test dataset
        dataset = IDRID(cfg, split='test')
        sampler = None
        shuffle = False

    dataloader = DataLoader(dataset,
                            batch_size=cfg.dataset.batch_size,
                            shuffle=shuffle,
                            sampler=sampler)
    
    return dataset, dataloader, pos_weight

def get_eyepacs_dataset(cfg, split="train"):
    pos_weight = None

    if split in ['train', 'eval']:
        # Split train/val 80/20
        train_size = int(0.8 * len(dataset))
        val_size = len(dataset) - train_size
        generator = torch.Generator().manual_seed(42)
        train_dataset, val_dataset = random_split(dataset, [train_size, val_size], generator=generator)

        if split == 'train':
            dataset = train_dataset
            # Compute class weights for WeightedRandomSampler
            labels = torch.tensor([train_dataset.dataset[i][1] for i in train_dataset.indices])
            class_counts = torch.bincount(labels.long())
            class_weights = 1.0 / class_counts.float()
            pos_weight = class_counts[0]/class_counts[1]
            sample_weights = class_weights[labels.long()]
            sampler = WeightedRandomSampler(weights=sample_weights,
                                            num_samples=len(sample_weights),
                                            replacement=True)
            shuffle = False  # sampler handles shuffling
        else:
            dataset = val_dataset
            sampler = None
            shuffle = False
    else:
        # Test dataset
        dataset = IDRID(cfg, split='test')
        sampler = None
        shuffle = False

    dataloader = DataLoader(dataset,
                            batch_size=cfg.dataset.batch_size,
                            shuffle=shuffle,
                            sampler=sampler)
    
    return dataset, dataloader, pos_weight   