import torch
import os
import pandas as pd
from torch.utils.data import Dataset
from pathlib import Path
from collections import defaultdict


class HAPT(Dataset):
    def __init__(self, cfg, split):
        super().__init__()
        self.split = split
        self.users = []
        if split == "train":
            for i in range(21):
                self.users.append(i+1)
        elif split == "val":
            self.users = [28, 29, 30]
        elif split == "test":
            self.users = [22, 23, 24, 25, 26, 27]
        else:
            print("invalid split")
            exit()
        self.raw_data_folder = os.path.join(cfg.dataset.path,"RawData")
        self.label_path = os.path.join(self.raw_data_folder,"labels.txt")
        self.label_dict = self.load_labels_by_experiment()
        self.window_size = cfg.dataset.window_size
        self.window_shift = cfg.dataset.window_shift
        self.data = []
        self.labels = []
        for user in self.users:
            self.load_user_data(user)


    def load_user_data(self, user_ID): #creates and appends all sliding windows for one user to self.data
        # load acc sensor files for one user (in self.raw_data_folder under names like 'acc_expXX_userYY.txt'):
        for i in range(61):
            if (i+1) < 10:
                acc_file_name = f"acc_exp0{i+1}_user{user_ID}.txt"
                gyro_file_name = f"gyro_exp0{i+1}_user{user_ID}.txt"
            else: 
                acc_file_name = f"acc_exp{i+1}_user{user_ID}.txt"
                gyro_file_name = f"gyro_exp{i+1}_user{user_ID}.txt"
            acc_file_path = os.path.join(self.raw_data_folder, acc_file_name)
            gyro_file_path = os.path.join(self.raw_data_folder, gyro_file_name)
            if os.path.exists(acc_file_path): #there are no instances where acc file exists, but not gyro file
                # print(acc_file_path)
                # split lines (=timesteps) to get sliding windows of size self.window_size and shift self.window_shift with corresponding label(s) from 'labels'
                acc = self.load_sensor_file(acc_file_path)
                gyro = self.load_sensor_file(gyro_file_path)
                self.create_windows(acc, gyro, i+1)


    def create_windows(self, acc, gyro, exp):
        T = acc.shape[0]

        for start in range(0, T - self.window_size + 1, self.window_shift):
            acc_win = acc[start:start + self.window_size]     # (T, 3)
            gyro_win = gyro[start:start + self.window_size]   # (T, 3)

            window = torch.cat((acc_win, gyro_win), dim=1)    # (T, 6)
            window = window.T                                 # (6, T)

            # Z-Norm
            mean = window.mean(dim=1, keepdim=True)
            std = window.std(dim=1, keepdim=True)
            window = (window - mean) / (std + 1e-6)

            self.data.append(window)
            self.labels.append(self.get_majority_label(self.label_dict[exp], start))
  
    
    def load_sensor_file(self, path):
        with open(path, "r") as f:
            data = [
                [float(x) for x in line.strip().split()]
                for line in f
            ]
        return torch.tensor(data, dtype=torch.float)  # (T, C)
    


    def load_labels_by_experiment(self):
        labels_by_exp = defaultdict(list)

        with open(self.label_path, "r") as f:
            for line in f:
                exp_id, user_id, activity, start, end = map(int, line.split())
                labels_by_exp[exp_id].append((start, end, activity))

        return labels_by_exp


    def get_majority_label(self, labels, window_start):
        """
        labels: List[(start, end, activity)]
        window_start: int
        window_size: int
        """
        window_end = window_start + self.window_size - 1
        overlap_per_activity = defaultdict(int)

        for seg_start, seg_end, activity in labels:
            # no overlap
            if seg_end < window_start or seg_start > window_end:
                continue

            # calculate overlap
            overlap_start = max(seg_start, window_start)
            overlap_end   = min(seg_end, window_end)

            overlap_len = overlap_end - overlap_start + 1
            overlap_per_activity[activity] += overlap_len

        if not overlap_per_activity:
            return 0  #no activity in window

        # return majority
        return max(overlap_per_activity, key=overlap_per_activity.get)
        
    

            

    def __getitem__(self, index):
        # get window and corresponding label(s).
        return self.data[index], self.labels[index]
        

    def __len__(self):
        return len(self.data)