import torch
import os
import pandas as pd
from torch.utils.data import Dataset
from torchvision import transforms
from PIL import Image
from preprocessing.trim_and_resize import trim_and_resize




class ImageNet(Dataset):
    def __init__(self, cfg, split):
        super().__init__()
        self.split = split
        
        split_name = "val" if split == "eval" else split
        
        self.image_dir = os.path.join(cfg.dataset.path, split_name)
        self.label_file = os.path.join(cfg.dataset.path, split_name + ".csv")
        self.image_size = cfg.dataset.image_size

        # Load metadata
        self.data = pd.read_csv(self.label_file)

        if split == "train":
            self.transform = transforms.Compose([
                transforms.Resize((self.image_size, self.image_size)),
                transforms.RandomHorizontalFlip(),
                transforms.RandomRotation(cfg.dataset.aug_rot_angle),
                transforms.ColorJitter(),
                transforms.ToTensor(),
                transforms.Normalize(
                    mean=[0.485, 0.456, 0.406],
                    std=[0.229, 0.224, 0.225]
                ),
            ])
        else:
            self.transform = transforms.Compose([
                transforms.Resize((self.image_size, self.image_size)),
                transforms.ToTensor(),
                transforms.Normalize(
                    mean=[0.485, 0.456, 0.406],
                    std=[0.229, 0.224, 0.225]
                ),
            ])

    def __getitem__(self, index):
        row = self.data.iloc[index]
        image_name = row['filename']
        label = int(row['label'])  # NOT binary

        image_path = os.path.join(self.image_dir, image_name)
        image = Image.open(image_path).convert("RGB")

        image = self.transform(image)
        return image, label

    def __len__(self):
        return len(self.data)

    

