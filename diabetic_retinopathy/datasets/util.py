from .idrid.dataset import IDRID
from .eyepacs.dataset import EyePACS
from torch.utils.data import random_split, DataLoader, ConcatDataset, Subset, WeightedRandomSampler
import torch
from torchvision import transforms



def get_dataset(cfg, split='train', target_per_class=300):
    """
    Returns dataset and dataloader with class balancing using WeightedRandomSampler.
    Uses the transforms defined in the IDRID Dataset class.
    """
    if cfg.dataset.name == "IDRID":
        dataset, dataloader = get_idrid_dataset(cfg,split=split)
        
    elif cfg.dataset.name == "EyePACS":
        dataset, dataloader= get_eyepacs_dataset(cfg, split=split)
    else:
        print("No dataset selected")
        exit()

    return dataset, dataloader 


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
            #pos_weight = class_counts[0]/class_counts[1]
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
    
    return dataset, dataloader

def get_eyepacs_dataset(cfg, split="train"):
    dataset = EyePACS(cfg, split=split)
    pos_weight = None

    if split in ['train', 'eval']:
        if split == 'train':
            # Compute class weights for WeightedRandomSampler
            labels = torch.tensor([dataset[i][1] for i in range(len(dataset))])

            class_counts = torch.bincount(labels.long())
            class_weights = 1.0 / class_counts.float()

            pos_weight = class_counts[0] / class_counts[1]

            sample_weights = class_weights[labels.long()]

            sampler = WeightedRandomSampler(
                weights=sample_weights,
                num_samples=len(sample_weights),
                replacement=True
            )

            shuffle = False  # sampler handles shuffling

        else:
            sampler = None
            shuffle = False
    else:
        # Test dataset
        sampler = None
        shuffle = False

    dataloader = DataLoader(dataset,
                            batch_size=cfg.dataset.batch_size,
                            shuffle=shuffle,
                            sampler=sampler)
    
    return dataset, dataloader   
    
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
