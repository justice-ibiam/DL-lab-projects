import torch
import os
import pandas as pd
from torch.utils.data import Dataset
from torchvision import transforms
from PIL import Image



class IDRID(Dataset):
    def __init__(self, cfg, split):
        super().__init__()
        self.split = split
        self.image_dir = os.path.join(cfg.dataset.path,"images",split)
        self.label_file= os.path.join(cfg.dataset.path,"labels",f"{split}.csv")

        self.data = pd.read_csv(self.label_file)

        if split=="train":
            self.transform = transforms.Compose([
                transforms.Resize((cfg.dataset.image_size, cfg.dataset.image_size)),
                transforms.RandomHorizontalFlip(),
                transforms.RandomRotation(cfg.dataset.aug_rot_angle),
                transforms.ToTensor(),
            ])
        else:
            self.transform = transforms.Compose([
                transforms.Resize(256,256),
                transforms.ToTensor(),
            ])

    def __getitem__(self, index):
        image_name = self.data.iloc[index]['Image name']
        label = int(self.data.iloc[index]['Retinopathy grade'])

        if not image_name.lower().endswith(('.jpg', '.jpeg', '.png', '.tif')):
            image_name += '.jpg' 
              
        image_path = os.path.join(self.image_dir, image_name)
        image  = Image.open(image_path).convert("RGB")
        image = self.transform(image)
        label = torch.tensor(label, dtype=torch.long)
        return image,label


    def __len__(self):
        return len(self.data)
    

