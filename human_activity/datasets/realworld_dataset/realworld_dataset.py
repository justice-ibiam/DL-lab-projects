import os
import pandas as pd
import numpy as np
import torch
from torch.utils.data import Dataset


class RealWorld(Dataset):
    def __init__(self, cfg, split, transform=None):
        super().__init__()
        self.split = split
        self.cfg = cfg
        self.transform = transform
        
        users = self.get_users(split)
        
        # cache_file = f"{self.cfg.dataset.path}/{self.split}_windows_v2.npz"
        cache_file = f"{self.cfg.dataset.path}/{self.split}_windows_v10.npz"
        
        if os.path.exists(cache_file):
            loaded = np.load(cache_file)
            self.data = torch.from_numpy(loaded["data"])     # (N, 250, 42)
            self.labels = torch.from_numpy(loaded["labels"]) # (N,)

            # loaded = np.load(cache_file)
            # self.data = [torch.from_numpy(d) for d in loaded["data"]]
            # self.labels = [torch.from_numpy(np.array(l)) for l in loaded["labels"]]
            # self.data = torch.from_numpy(loaded["data"])
            # self.labels = torch.from_numpy(loaded["labels"])
        else:
            data, labels = self.build_windows(users)
            np.savez(
                        cache_file,
                        data=np.stack(data),      # (N, 250, 42)
                        labels=np.array(labels)   # (N,)
                    )

            # self.data = data
            # self.labels = labels
            # self.data = torch.from_numpy(np.array(data))
            # self.labels = torch.from_numpy(np.array(labels))
            self.data = [torch.from_numpy(d) for d in data]
            self.labels = [torch.tensor(l) for l in labels]

        assert len(self.data) == len(self.labels), "Data/label mismatch"
        # print(f"{split.upper()} set: {len(self.data)} windows, "
        #       f"Shape: {self.data.shape}")
        

    def __getitem__(self, index):
        data = self.data[index]
        
        if self.transform is not None:
            data = self.transform(data)
            
        label = self.labels[index]
        # label = label - 1
        return data.float(), label.long()
    
    def __len__(self):
        return len(self.data)
    
    def get_users(self, split):
        train_users = [1, 2, 5, 8, 11, 12, 13, 15]
        val_users = [3]
        test_users = [9, 10]
        if split == 'train':
            return train_users
        elif split == 'eval':
            return val_users
        elif split == 'test':
            return test_users
        else:
            raise ValueError("Split must be 'train', 'eval', or 'test'")

    def build_windows(self, users: list):
        data = []
        label = []
        dataset_dir = self.cfg.dataset.path
        offset = 300
        activities = ['standing', 'sitting', 'walking', 'climbingup', 'climbingdown', 'jumping', 'lying', 'running']
        # activities = [ 'sitting', 'climbingdown', 'jumping', 'lying', 'running']
        positions = ['chest', 'waist', 'shin', 'thigh', 'upperarm', 'forearm', 'head']
        sensors = ['acc', 'Gyroscope']

        for user in users:
            for activity_id in range(len(activities)):
                activity_data = {}
                for position in positions:
                    for sensor in sensors:
                        path = f"{dataset_dir}/proband{user}/data/{sensor}_{activities[activity_id]}_{position}.csv"
                        if os.path.exists(path):
                            df = pd.read_csv(path, sep=",")
                            activity_data[(sensor, position)] = df.iloc[offset:-offset][["attr_x", "attr_y", "attr_z"]].to_numpy()
                        else:
                            continue
            
                smallest_size = 100000000
                for value in activity_data.values():
                    if value.shape[0] < smallest_size:
                        smallest_size = value.shape[0]
                for key in activity_data.keys():
                    activity_data[key] = activity_data[key][0:smallest_size]
                
                print(f"User {user}, Activity {activities[activity_id]}: {len(activity_data.keys())} sensors")
                
                if len(activity_data.keys()) == 14:
                    merged = np.concatenate(list(activity_data.values()), axis=1)
                    print(f"Merged shape: {merged.shape}")
                    data.append(merged)
                    label.append(np.ones(smallest_size, dtype=int) * (activity_id))
                else:
                    continue

        if len(data) == 0:
            print("WARNING: No valid data found!")
            return [], []

        merged_2d = np.vstack(data)
        merged_label = np.concatenate(label)
        
        # print(f"Total samples: {len(merged_2d)}")
        # print(f"Total labels: {len(merged_label)}")
        
        # Sliding window parameters
        data_windows = []
        label_windows = []
        window_length = 250
        window_shift = 125
        num_samples = len(merged_2d)
        start = 0
        
        while start + window_length <= num_samples:
            # Extract window 
            window_data = merged_2d[start:start + window_length]
            mean = window_data.mean() #dim=0, keepdim=True
            std = window_data.std() #dim=0, keepdim=True
            window_data = (window_data - mean) / (std + 1e-6)
            window_labels = merged_label[start:start + window_length]
            
            # Use majority voting to get single label for the window
            unique, counts = np.unique(window_labels, return_counts=True)
            majority_label = unique[np.argmax(counts)]
            
            data_windows.append(window_data)
            label_windows.append(majority_label)  # Single label, not array
            
            start += window_shift
        
        # print(f"Created {len(data_windows)} windows")
        # print(f"Window shape: {data_windows[0].shape if data_windows else 'No windows'}")
        
        return data_windows, label_windows
    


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