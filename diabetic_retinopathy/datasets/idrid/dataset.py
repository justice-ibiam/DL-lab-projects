import torch
from torch.utils.data import Dataset


class IDRID(Dataset):
    def __init__(self, cfg, split):
        super().__init__()
        # TODO:

    def __getitem__(self, index):
        # TODO: Load image and label for index

        return torch.zeros((3, 256, 256)), torch.zeros(())

    def __len__(self):
        # TODO: Return number of samples
        return 1
