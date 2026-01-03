from .hapt import HAPT
from .realworld_dataset.realworld_dataset import RealWorld
import torch
from torch.utils.data import DataLoader
import numpy as np
import os
import pandas as pd
from torch.nn.utils.rnn import pad_sequence
from .realworld_dataset.sensor_data_augmentation import SensorDataAugmentation
from .realworld_dataset.augmented_dataset import AugmentedRealWorld



def get_dataset(cfg, split='train'):
    if cfg.dataset.name == "hapt":
        dataset, dataloader = get_hapt_dataset(cfg, split = split)
        return dataset, dataloader
    elif cfg.dataset.name == "real_world":
        dataset, dataloader = get_realworld_dataset(cfg, split=split)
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

def compute_class_count(loader, num_classes):
    class_count = torch.zeros(num_classes, dtype=torch.long)

    for _, y in loader:
        # y shape: (B, 1) or (B,)
        y = y.view(-1)
        class_count += torch.bincount(y, minlength=num_classes)

    return class_count

def compute_class_weights(loader, cfg):
    num_classes = getattr(cfg.dataset, 'num_classes',12)
    class_count = compute_class_count(loader, num_classes)
    class_weights = 1.0 / class_count.float()
    class_weights = class_weights / class_weights.sum() * num_classes
    print(f"Class count: {class_count}")
    print(f"Class weights: {class_weights}")
    return class_weights


def collate_fn_realworld(batch):
    """
    Custom collate function for variable length sequences
    """
    data, labels = zip(*batch)
    
    # Convert to tensors if not already
    data = [d if isinstance(d, torch.Tensor) else torch.tensor(d) for d in data]
    
    # Get lengths before padding
    lengths = torch.tensor([len(d) for d in data])
    
    # Pad sequences
    padded_data = pad_sequence(data, batch_first=True, padding_value=0)
    labels = torch.stack(labels) if all(isinstance(l, torch.Tensor) for l in labels) else torch.tensor(labels)
    
    return padded_data, labels


def get_realworld_dataset(cfg, split):
    mean, std = compute_rworld_normalization_stats(cfg)
   
    transform = lambda x: (x - mean)/std
    base_dataset = RealWorld(cfg, split, transform=transform)
    if split == 'train':
        augmentation = SensorDataAugmentation(
            noise_std=0.01,
            jitter_std=0.03,
            scale_range=(0.9, 1.1),
            rotation_angle=15
        )
        dataset = AugmentedRealWorld(base_dataset, augmentation, training=True)
    else:
        dataset = base_dataset
    shuffle = split == 'train'
    dataloader = DataLoader(
        dataset,
        batch_size=cfg.dataset.batch_size, 
        shuffle=shuffle,
        collate_fn=collate_fn_realworld 
    )

    return dataset, dataloader

def compute_rworld_normalization_stats(cfg):
    users = [1, 2, 5, 8, 11, 12, 13, 15]
    data =[]
    dataset_dir = cfg.dataset.path
    activities = ['standing', 'sitting', 'walking', 'climbingup', 'climbingdown', 'jumping', 'lying', 'running']
    positions = ['chest', 'waist', 'shin', 'thigh', 'upperarm', 'forearm', 'head']
    sensors = ['acc', 'Gyroscope']


    for user in users:
        for activity_id in range(len(activities)):
            activity_data = {}
            for position in positions:
                for sensor in sensors:
                    path = f"{dataset_dir}/proband{user}/data/{sensor}_{activities[activity_id]}_{position}.csv"
                    if os.path.exists(path):
                        activity_data[(sensor, position)] = pd.read_csv(path)[["attr_x", "attr_y", "attr_z"]].to_numpy()
                    else:
                        continue
        
            smallest_size = 100000000
            for value in activity_data.values():
                if value.shape[0] < smallest_size:
                    smallest_size = value.shape[0]
            for key in activity_data.keys():
                activity_data[key] = activity_data[key][0:smallest_size]
            # print(len(activity_data.keys()))
            if(len(activity_data.keys()) == 14):
                merged = np.concatenate(list(activity_data.values()), axis=1)
                # print(merged.shape)
                data.append(merged)
                # print(len(data))
            else:
                continue

    merged_2d = np.vstack(data)
    # print(len(merged_2d))

    mean = merged_2d.mean(axis=0)
    std = merged_2d.std(axis=0)
    
    # print("Computed normalization statistics from training data:")
    # print(f"Mean: {mean}")
    # print(f"Std:  {std}")

    return torch.tensor(mean, dtype=torch.float32), torch.tensor(std, dtype=torch.float32)

