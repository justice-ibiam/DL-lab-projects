from .hapt import HAPT
import torch
from torch.utils.data import DataLoader
import numpy as np
import os



def get_dataset(cfg, split='train'):
    if cfg.dataset.name == "hapt":
        dataset, dataloader = get_hapt_dataset(cfg, split = split)
        return dataset, dataloader
    else:
        raise ValueError("dataset name incorrect or missing")

def get_hapt_dataset(cfg, split='train'):
    mean, std = compute_normalization_stats(cfg)
   
    transform = lambda x: (x - mean)/std
    dataset = HAPT(cfg, split, transform=transform)
    shuffle = split == 'train'
    dataloader = DataLoader(dataset,batch_size=cfg.dataset.batch_size, shuffle=shuffle)

    return dataset, dataloader

def compute_normalization_stats(cfg):
    """
    Compute mean and std from TRAINING data.
    """
    train_users = [f'user{i:02d}' for i in range(1, 22)]
    train_experiments = [f'exp{i:02d}' for i in range(1, 44)]
    
    all_data = []
    
    for user in train_users:
        user_id = int(user[4:6])
        for exp in train_experiments:
            exp_id = int(exp[3:5])
            
            acc_path = os.path.join(
                f'{cfg.dataset.path}/RawData/',
                f"acc_{exp}_{user}.txt"
            )
            gyro_path = os.path.join(
                f'{cfg.dataset.path}/RawData/',
                f"gyro_{exp}_{user}.txt"
            )
            
            if not os.path.exists(acc_path):
                continue
            
            acc_data = np.loadtxt(acc_path)
            gyro_data = np.loadtxt(gyro_path)
            sensor_data = np.concatenate((acc_data, gyro_data), axis=1)
            all_data.append(sensor_data)
    
    all_data = np.concatenate(all_data, axis=0)  # (total_samples, 6)
    
    mean = all_data.mean(axis=0)
    std = all_data.std(axis=0)
    
    print("Computed normalization statistics from training data:")
    print(f"Mean: {mean}")
    print(f"Std:  {std}")
    
    return torch.tensor(mean, dtype=torch.float32), torch.tensor(std, dtype=torch.float32)