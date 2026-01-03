import torch

class AugmentedRealWorld(torch.utils.data.Dataset):
    """
    Wrapper around RealWorld dataset that applies augmentation
    """
    def __init__(self, base_dataset, augmentation=None, training=True):
        self.base_dataset = base_dataset
        self.augmentation = augmentation
        self.training = training
        
        if self.augmentation:
            self.augmentation.training = training

    def __getitem__(self, index):
        data, label = self.base_dataset[index]
        
        if self.training and self.augmentation:
            data = self.augmentation(data, augment_prob=0.5)
        
        return data, label

    def __len__(self):
        return len(self.base_dataset)