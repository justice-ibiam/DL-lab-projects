import torch
import os
import pandas as pd
from torch.utils.data import Dataset
import numpy as np
from collections import Counter


# class HAPT(Dataset):
#     def __init__(self, cfg, split, transform=None):
#         super().__init__()
#         self.split = split
#         self.cfg = cfg
#         self.transform = transform
#         users = self.get_users(split)
#         experiments = self.get_experiments(split)
#         self.lengths = {}
#         cache_file = f"{self.cfg.dataset.path}/{self.split}_windows.npz"
#         if os.path.exists(cache_file):
#             loaded = np.load(cache_file)
#             self.data = torch.from_numpy(loaded["data"])
#             self.labels = torch.from_numpy(loaded["labels"])
#         else:
#             data = self.build_data(users, experiments)
#             labels = self.build_label(users, experiments)
#             np.savez(cache_file, data=data, labels=labels)
#             self.data = torch.from_numpy(data)
#             self.labels = torch.from_numpy(labels)

#         assert len(self.data) == len(self.labels), "Data/label mismatch"
            
        
        



#     def __getitem__(self, index):
#         data = self.data[index]

#         if self.transform != None:
#             data = self.transform(data)
#         label = self.labels[index]

#         return data.float(),label.long()
    
#     def __len__(self):
#         return len(self.data)
    
#     def get_users(self, split):
#         train_users = ['user01', 'user02', 'user03', 'user04', 'user05', 'user06', 'user07','user08', 'user09', 'user10', 'user11', 'user12','user13',
#                         'user14', 'user15', 'user16', 'user17', 'user18', 'user19', 'user20','user21']
#         val_users = ['user28','user29','user30']
#         test_users = ['user22','user23','user24','user25','user26','user27']

#         if split == 'train':
#             return train_users
#         elif split == 'eval':
#             return val_users
#         elif split == 'test':
#             return test_users
#         else:
#             raise ValueError("please select split") 
        
#     def get_experiments(self, split):
#         train_experiments = ['exp01','exp02','exp03','exp04','exp05','exp06','exp07','exp08','exp09','exp10','exp11','exp12','exp13','exp14',
#                'exp15','exp16','exp17','exp18','exp19','exp20','exp21','exp22','exp23','exp24','exp25','exp26','exp27','exp28',
#                'exp29','exp30','exp31','exp32','exp33','exp34','exp35','exp36','exp37','exp38','exp39','exp40','exp41','exp42',
#                'exp43']
#         val_experiments = ['exp56','exp57','exp58','exp59','exp60','exp61']
#         test_experiments = ['exp44','exp45','exp46','exp47','exp48','exp49','exp50','exp51','exp52','exp53','exp54','exp55']

#         if split == 'train':
#             return train_experiments
#         elif split == 'eval':
#             return val_experiments
#         elif split == 'test':
#             return test_experiments
#         else:
#             raise ValueError("please select split")

#     def build_data(self, users: list, experiments: list):
#         data = {}
#         for user in users:
#             for exp in experiments:
#                 acc_path = os.path.join(f'{self.cfg.dataset.path}/RawData/',f"acc_{exp}_{user}.txt")
#                 gyro_path = os.path.join(f'{self.cfg.dataset.path}/RawData/',f"gyro_{exp}_{user}.txt")
                
#                 if(os.path.exists(acc_path)):
#                     acc_data = np.loadtxt(acc_path)
#                     gyr_data = np.loadtxt(gyro_path)
#                     data[(int(exp[3:5]), int(user[4:6]))] = np.concatenate((acc_data, gyr_data), axis=1)
#                     self.lengths[(int(exp[3:5]), int(user[4:6]))] = acc_data.shape[0]
#                 else:
#                     continue

#         data_stack = []
#         window_length = self.cfg.dataset.window_length
#         window_shift = self.cfg.dataset.window_shift

#         for stack in sorted(data.keys()):
#             start = 0
#             num_rows = len(data[stack])
#             while start + window_length < num_rows:
#                 temp_stack = data[stack][start: start+window_length]
#                 data_stack.append(temp_stack)
#                 start += window_shift

#         return np.array(data_stack, dtype=np.float32)
            

#     def build_label(self, users: list, experiments: list):
#         labels_txt = np.loadtxt(f"{self.cfg.dataset.path}/RawData/labels.txt")
#         user_indices = [int(user[4:6]) for user in users]
#         exp_indices = [int(exp[3:5]) for exp in experiments]
#         useful_labels = []
#         label_dict = {}

#         #Filter label.txt to get the concerned mappings]
#         for label in labels_txt:
#             if int(label[0]) in exp_indices and int(label[1]) in user_indices:
#                 useful_labels.append(label) 

#         if len(self.lengths) > 0:
#             keys = self.lengths.keys()
#             for user in user_indices:
#                     for exp in exp_indices:
#                         if (exp, user) in keys:
#                             label_dict[(exp, user)] = np.zeros(self.lengths[(exp, user)], dtype=np.int_)
#                         else:
#                             continue
                       
#         else:
#             for user in user_indices:
#                 for exp in exp_indices:
#                     path = os.path.join(f"{self.cfg.dataset.path}/RawData/",f"acc_exp{exp:02d}_user{user:02d}.txt")
#                     if(os.path.exists(path)):
#                         label_dict[(exp, user)] = np.zeros((np.loadtxt(path)).shape[0], dtype=np.int_)
#                     else:
#                         continue



#         for row in useful_labels:
#             start = int(row[3])-1
#             end = int(row[4])
#             label_dict[int(row[0]),int(row[1])][start:end] = int(row[2]) 

#         label_stack = []
#         window_length = self.cfg.dataset.window_length
#         window_shift = self.cfg.dataset.window_shift

#         for stack in sorted(label_dict.keys()):
#             start = 0
#             num_rows = len(label_dict[stack])
#             while start + window_length < num_rows:
#                 temp_stack = label_dict[stack][start: start+window_length]
#                 label_stack.append(temp_stack)
#                 start += window_shift
#         label_stack = np.array(label_stack, dtype=np.int64)

#         return np.array(label_stack, dtype=np.int64)
    



class HAPT(Dataset):
    """
    HAPT Dataset with proper windowing and label aggregation.
    
    Key fixes:
    1. Sequence-to-label classification (one label per window)
    2. No data leakage between splits
    3. Proper label aggregation using majority voting
    4. Correct tuple ordering for data/label dictionaries
    """
    
    def __init__(self, cfg, split, transform=None):
        super().__init__()
        self.split = split
        self.cfg = cfg
        self.transform = transform
        
        users = self.get_users(split)
        experiments = self.get_experiments(split)
        
        cache_file = f"{self.cfg.dataset.path}/{self.split}_windows_v2.npz"
        
        if os.path.exists(cache_file):
            loaded = np.load(cache_file)
            self.data = torch.from_numpy(loaded["data"])
            self.labels = torch.from_numpy(loaded["labels"])
        else:
            data, labels = self.build_windows(users, experiments)
            np.savez(cache_file, data=data, labels=labels)
            self.data = torch.from_numpy(data)
            self.labels = torch.from_numpy(labels)

        assert len(self.data) == len(self.labels), "Data/label mismatch"
        print(f"{split.upper()} set: {len(self.data)} windows, "
              f"Shape: {self.data.shape}")

    def __getitem__(self, index):
        data = self.data[index]
        
        if self.transform is not None:
            data = self.transform(data)
            
        label = self.labels[index]
        label = label - 1
        return data.float(), label.long()
    
    def __len__(self):
        return len(self.data)
    
    def get_users(self, split):
        train_users = [f'user{i:02d}' for i in range(1, 22)]
        val_users = [f'user{i:02d}' for i in range(28, 31)]
        test_users = [f'user{i:02d}' for i in range(22, 28)]

        if split == 'train':
            return train_users
        elif split == 'eval':
            return val_users
        elif split == 'test':
            return test_users
        else:
            raise ValueError("Split must be 'train', 'eval', or 'test'")
        
    def get_experiments(self, split):
        train_experiments = [f'exp{i:02d}' for i in range(1, 44)]
        val_experiments = [f'exp{i:02d}' for i in range(56, 62)]
        test_experiments = [f'exp{i:02d}' for i in range(44, 56)]

        if split == 'train':
            return train_experiments
        elif split == 'eval':
            return val_experiments
        elif split == 'test':
            return test_experiments
        else:
            raise ValueError("Split must be 'train', 'eval', or 'test'")

    def build_windows(self, users: list, experiments: list):
        """
        Build sliding windows with proper label aggregation.
        Returns windows with shape (N, window_length, 6) and labels (N,)
        """
        # Load labels.txt once
        labels_txt = np.loadtxt(f"{self.cfg.dataset.path}/RawData/labels.txt")
        user_indices = [int(user[4:6]) for user in users]
        exp_indices = [int(exp[3:5]) for exp in experiments]
        
        # Filter relevant labels
        relevant_labels = []
        for label_row in labels_txt:
            exp_id, user_id = int(label_row[0]), int(label_row[1])
            if exp_id in exp_indices and user_id in user_indices:
                relevant_labels.append(label_row)
        
        data_windows = []
        label_windows = []
        
        window_length = self.cfg.dataset.window_length
        window_shift = self.cfg.dataset.window_shift
        
        # Process each user-experiment combination
        for user in users:
            user_id = int(user[4:6])
            for exp in experiments:
                exp_id = int(exp[3:5])
                
                acc_path = os.path.join(
                    f'{self.cfg.dataset.path}/RawData/',
                    f"acc_{exp}_{user}.txt"
                )
                gyro_path = os.path.join(
                    f'{self.cfg.dataset.path}/RawData/',
                    f"gyro_{exp}_{user}.txt"
                )
                
                if not os.path.exists(acc_path):
                    continue
                
                # Load sensor data
                acc_data = np.loadtxt(acc_path)
                gyro_data = np.loadtxt(gyro_path)
                sensor_data = np.concatenate((acc_data, gyro_data), axis=1)  # (T, 6)
                
                # Build label sequence for this recording
                num_samples = sensor_data.shape[0]
                label_sequence = np.zeros(num_samples, dtype=np.int64)
                
                # Assign labels to timesteps
                for label_row in relevant_labels:
                    if int(label_row[0]) == exp_id and int(label_row[1]) == user_id:
                        start_idx = int(label_row[3]) - 1  # 1-indexed to 0-indexed
                        end_idx = int(label_row[4])
                        activity_id = int(label_row[2])
                        label_sequence[start_idx:end_idx] = activity_id
                
                # Create sliding windows
                start = 0
                while start + window_length <= num_samples:
                    # Extract window
                    window_data = sensor_data[start:start + window_length]
                    window_labels = label_sequence[start:start + window_length]
                    
                    # Aggregate labels: use majority voting
                    # Filter out label 0 (unlabeled/transition periods)
                    valid_labels = window_labels[window_labels > 0]
                    
                    if len(valid_labels) > 0:
                        # Use most common label
                        label_counts = Counter(valid_labels)
                        majority_label = label_counts.most_common(1)[0][0]
                        
                        data_windows.append(window_data)
                        label_windows.append(majority_label)
                    
                    start += window_shift
        
        data_windows = np.array(data_windows, dtype=np.float32)
        label_windows = np.array(label_windows, dtype=np.int64)
        
        return data_windows, label_windows
