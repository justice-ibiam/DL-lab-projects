from .idrid.dataset import IDRID
from .eyepacs.dataset import EYEPACS
from torch.utils.data import random_split, DataLoader, ConcatDataset, Subset, WeightedRandomSampler, Dataset
import torch
from torchvision import transforms
from torch.utils.data import random_split
from torchvision.datasets import ImageFolder
from PIL import Image, ImageFile

ImageFile.LOAD_TRUNCATED_IMAGES = True 

class ImageOnlyDataset(Dataset):
    def __init__(self, imagefolder):
        self.imagefolder = imagefolder

    def __len__(self):
        return len(self.imagefolder)

    def __getitem__(self, idx):
        img, _ = self.imagefolder[idx]   # discard label
        return img                       # return only image



def get_dataset(cfg, split='train', target_per_class=300):
    """
    Returns dataset and dataloader with class balancing using WeightedRandomSampler.
    Uses the transforms defined in the IDRID Dataset class.
    """
    if cfg.dataset.name == "IDRID":
        dataset, dataloader = get_idrid_dataset(cfg,split=split)
        
    elif cfg.dataset.name == "eyepacs":
        dataset, dataloader = get_eyepacs_dataset(cfg, split=split)
    elif cfg.dataset.name == "imagenet":
        dataset, dataloader = get_imagenet_dataset(cfg)
    elif cfg.dataset.name == "eyepac_mae":
        dataset, dataloader = get_eyepac_mae_dataset(cfg)
    else:
        print("No dataset selected")
        exit()

    return dataset, dataloader 


def get_idrid_dataset(cfg,split):
    dataset = IDRID(cfg, split=None)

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
    
    return dataset, dataloader

def get_eyepacs_dataset(cfg, split="train"):
    dataset = EYEPACS(cfg, split=split)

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

def get_imagenet_dataset(cfg, split="train"):
    dataset = ImageFolder(cfg.dataset.path, )

    train_transforms = transforms.Compose([
        transforms.RandomResizedCrop(cfg.dataset.image_size),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        # transforms.Normalize(
        #     mean=[0.485, 0.456, 0.406],
        #     std=[0.229, 0.224, 0.225]
        # ),
    ])

    val_transforms = transforms.Compose([
        transforms.Resize(cfg.dataset.image_size),
        transforms.CenterCrop(cfg.dataset.image_size),
        transforms.ToTensor(),
        # transforms.Normalize(
        #     mean=[0.485, 0.456, 0.406],
        #     std=[0.229, 0.224, 0.225]
        # ),
    ])

    total_len = len(dataset)
    train_len = int(0.9 * total_len)
    val_len = total_len - train_len

    train_dataset, val_dataset = random_split(dataset, [train_len, val_len]) 

    train_dataset.dataset.transform = train_transforms
    val_dataset.dataset.transform   = val_transforms

    train_loader = DataLoader(
        train_dataset,
        batch_size=cfg.dataset.batch_size,
        shuffle=True,
        num_workers=2,
        pin_memory=True
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=cfg.dataset.batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=True
    )

    if split=="train":
        return train_dataset, train_loader
    else:
        return val_dataset, val_loader

def safe_loader(path):
    try:
        return Image.open(path).convert("RGB")
    except Exception as e:
        print(f"Warning: skipping corrupted image {path}")
        # Return a black image of the right size
        return torch.zeros(3, 256, 256)  # Adjust size to match your image_size
    
def get_eyepac_mae_dataset(cfg, split="train"):
    base_dataset = ImageFolder(cfg.dataset.path)

    train_transforms = transforms.Compose([
        transforms.RandomResizedCrop(cfg.dataset.image_size),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
    ])

    val_transforms = transforms.Compose([
        transforms.Resize(cfg.dataset.image_size),
        transforms.CenterCrop(cfg.dataset.image_size),
        transforms.ToTensor(),
    ])

    total_len = len(base_dataset)
    train_len = int(0.9 * total_len)
    val_len = total_len - train_len

    train_dataset, val_dataset = random_split(base_dataset, [train_len, val_len])

    # set transforms
    train_dataset.dataset.transform = train_transforms
    val_dataset.dataset.transform   = val_transforms

    #  wrap in ImageOnlyDataset so labels are removed
    train_dataset = ImageOnlyDataset(train_dataset)
    val_dataset   = ImageOnlyDataset(val_dataset)

    train_loader = DataLoader(
        train_dataset,
        batch_size=cfg.dataset.batch_size,
        shuffle=True,
        num_workers=0,
        pin_memory=True
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=cfg.dataset.batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=True
    )

    return (train_dataset, train_loader) if split=="train" else (val_dataset, val_loader)

