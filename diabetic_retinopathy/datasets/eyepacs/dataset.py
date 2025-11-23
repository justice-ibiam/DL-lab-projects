import torch
import os
import pandas as pd
from torch.utils.data import Dataset
from torchvision import transforms
from PIL import Image
#from preprocessing.ben_graham_preprocessing import ben_graham_preprocess
from preprocessing.trim_and_resize import trim_and_resize



class EYEPACS(Dataset):
    def __init__(self, cfg, split):
        super().__init__()
        self.split = split
        self.image_dir = os.path.join(cfg.dataset.path,cfg.dataset.path, ("val" if self.split=="eval" else self.split))
        self.label_file= os.path.join(cfg.dataset.path,cfg.dataset.path,f"{ ("val" if self.split=="eval" else self.split) }.csv")
        self.image_size = cfg.dataset.image_size

        self.data = pd.read_csv(self.label_file)

        #parameters for Ben Graham preprocessing
        #self.sigmaX = cfg.dataset.sigmaX
        #self.alpha = cfg.dataset.alpha
        #self.beta = cfg.dataset.beta
        #self.gamma = cfg.dataset.gamma



        if self.split=="train":
            self.transform = transforms.Compose([
                transforms.Resize(cfg.dataset.image_size),
                transforms.CenterCrop(cfg.dataset.image_size),
                transforms.RandomHorizontalFlip(),
                transforms.RandomRotation(cfg.dataset.aug_rot_angle),
                transforms.ColorJitter(),
                transforms.ToTensor(),
                transforms.Normalize(mean=[-0.072, 0.1758, 1.5109],
                                    std=[0.7338, 1.2853, 2.8217]),
            ])
        else:
            self.transform = transforms.Compose([
                transforms.Resize((self.image_size, self.image_size)),
                transforms.ToTensor(),
                transforms.Normalize(mean=[-0.072, 0.1758, 1.5109],
                                    std=[0.7338, 1.2853, 2.8217]),
            ])

    def __getitem__(self, index):
        image_name = self.data.iloc[index]['filename']
        label = 1 if int(self.data.iloc[index]['label']) > 1 else 0 

        if not image_name.lower().endswith(('.jpg', '.jpeg', '.png', '.tif')):
            image_name += '.jpg' 
              
        image_path = os.path.join(self.image_dir, image_name)
        image  = Image.open(image_path).convert("RGB")
        # image = trim_and_resize(image, self.image_size)
        #image = ben_graham_preprocess(image, self.sigmaX, self.alpha, self.beta, self.gamma, self.image_size)
        image = self.transform(image)
        label = torch.tensor(label, dtype=torch.float)
        return image,label


    def __len__(self):
        return len(self.data)
    

