from .idrid.dataset import IDRID
from .eyepacs.dataset import EYEPACS
from torch.utils.data import random_split, DataLoader, ConcatDataset, Subset, WeightedRandomSampler
import torch
from torchvision import transforms



def get_dataset(cfg, split='train', target_per_class=300):
