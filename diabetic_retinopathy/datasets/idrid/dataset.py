import torch
import os
import pandas as pd
from torch.utils.data import Dataset
from torchvision import transforms
from PIL import Image
from preprocessing.ben_graham_preprocessing import ben_graham_preprocess



class IDRID(Dataset):
    def __init__(self, cfg, split):
        super().__init__()
        self.split = split
        self.image_dir = os.path.join(cfg.dataset.path,"images", ("test" if self.split == "test" else "train"))
        self.label_file= os.path.join(cfg.dataset.path,"labels",f"{( "test" if self.split == "test" else "train")}.csv")
        self.image_size = cfg.dataset.image_size
        self.cfg = cfg.model
        self.data = pd.read_csv(self.label_file)

        #parameters for Ben Graham preprocessing
        self.sigmaX = cfg.dataset.sigmaX
        self.alpha = cfg.dataset.alpha
        self.beta = cfg.dataset.beta
        self.gamma = cfg.dataset.gamma



        if self.split=="train":
            self.transform = transforms.Compose([
                transforms.Resize((cfg.dataset.image_size, cfg.dataset.image_size)),
                transforms.RandomHorizontalFlip(),
                transforms.RandomRotation(cfg.dataset.aug_rot_angle),
                transforms.ColorJitter(),
                transforms.ToTensor(),
               # transforms.Normalize(mean=[0.485, 0.456, 0.406],
              #                      std=[0.229, 0.224, 0.225]),
                transforms.Normalize(mean=[0.3012, 0.7889, 3.0977],
                                    std=[0.1617, 0.2423, 0.5207]),
            ])
        else:
            self.transform = transforms.Compose([
                transforms.Resize((self.image_size, self.image_size)),
                transforms.ToTensor(),
             #   transforms.Normalize(mean=[0.485, 0.456, 0.406],
              #                      std=[0.229, 0.224, 0.225]),
                transforms.Normalize(mean=[0.3012, 0.7889, 3.0977],
                                    std=[0.1617, 0.2423, 0.5207]),
            ])

    def __getitem__(self, index):
        image_name = self.data.iloc[index]['Image name']
        label = int(self.data.iloc[index]['Retinopathy grade'])
        if not image_name.lower().endswith(('.jpg', '.jpeg', '.png', '.tif')):
            image_name += '.jpg' 
        image_path = os.path.join(self.image_dir, image_name)
        image  = Image.open(image_path).convert("RGB")
        #image = ben_graham_preprocess(image, self.sigmaX, self.alpha, self.beta, self.gamma, self.image_size)
        image = self.transform(image)
        if self.cfg.num_classes <= 2:
            label = 0 if label < 2 else 1
            label = torch.tensor(label, dtype=torch.float)
        else: 
            label = torch.tensor(label, dtype=torch.long)
        return image,label


    def __len__(self):
        return len(self.data)
    

