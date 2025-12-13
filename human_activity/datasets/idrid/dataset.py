import torch
import os
import pandas as pd
from torch.utils.data import Dataset
from torchvision import transforms
from PIL import Image
from preprocessing.ben_graham_preprocessing import ben_graham_preprocess, crop_fundus_circle
from preprocessing.trim_and_resize import trim_and_resize



class IDRID(Dataset):
    def __init__(self, cfg, split):
        super().__init__()
        self.split = split
        self.image_dir = os.path.join(cfg.dataset.path,"images", ("test" if self.split == "test" else "train"))
        self.label_file= os.path.join(cfg.dataset.path,"labels",f"{( "test" if self.split == "test" else "train")}.csv")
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
                transforms.Normalize(mean=[0.3012, 0.7889, 3.0977],
                                    std=[0.1617, 0.2423, 0.5207]),
            ])
        else:
            self.transform = transforms.Compose([
                transforms.Resize((self.image_size, self.image_size)),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.3012, 0.7889, 3.0977],
                                    std=[0.1617, 0.2423, 0.5207]),
            ])

    def __getitem__(self, index):
        image_name = self.data.iloc[index]['Image name']
        label = 1 if int(self.data.iloc[index]['Retinopathy grade']) > 1 else 0 

        if not image_name.lower().endswith(('.jpg', '.jpeg', '.png', '.tif')):
            image_name += '.jpg' 
              
        image_path = os.path.join(self.image_dir, image_name)
        image  = Image.open(image_path).convert("RGB")
        # image = crop_fundus_circle(image, threshold=10)
        # image = ben_graham_preprocess(image, sigma=10, scale=256)

            # CRITICAL: Convert numpy array to PIL Image
        # image = Image.fromarray(image)

        image = self.transform(image)
        label = torch.tensor(label, dtype=torch.float)
        return image,label


    def __len__(self):
        return len(self.data)
    

