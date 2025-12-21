import torch
import os
import pandas as pd
from torch.utils.data import Dataset
import numpy as np

class HAPT(Dataset):
    def __init__(self, cfg, split):
        super().__init__()
        self.split = split
        self.cfg = cfg
        users = self.get_users(split)
        experiments = self.get_experiments(split)
        self.data = self.build_data(users, experiments)
        self.labels = self.build_label(users, experiments)



    def __getitem__(self, index):
        data = self.data[index]
        label = self.labels[index]
        return data,label
    
    def __len__(self):
        return len(self.data)
    
    def get_users(self, split):
        train_users = ['user01', 'user02', 'user03', 'user04', 'user05', 'user06', 'user07','user08', 'user09', 'user10', 'user11', 'user12','user13',
                        'user14', 'user15', 'user16', 'user17', 'user18', 'user19', 'user20','user21']
        val_users = ['user28','user29','user30']
        test_users = ['user22','user23','user24','user25','user26','user27']

        if split == 'train':
            return train_users
        elif split == 'val':
            return val_users
        elif split == 'test':
            return test_users
        else:
            assert "please select split"
        
    def get_experiments(self, split):
        train_experiments = ['exp01','exp02','exp03','exp04','exp05','exp06','exp07','exp08','exp09','exp10','exp11','exp12','exp13','exp14',
               'exp15','exp16','exp17','exp18','exp19','exp20','exp21','exp22','exp23','exp24','exp25','exp26','exp27','exp28',
               'exp29','exp30','exp31','exp32','exp33','exp34','exp35','exp36','exp37','exp38','exp39','exp40','exp41','exp42',
               'exp43']
        val_experiments = ['exp56','exp57','exp58','exp59','exp60','exp61']
        test_experiments = ['exp44','exp45','exp46','exp47','exp48','exp49','exp50','exp51','exp52','exp53','exp54','exp55']

        if split == 'train':
            return train_experiments
        elif split == 'val':
            return val_experiments
        elif split == 'test':
            return test_experiments
        else:
            assert "please select split"

    def build_data(self, users: list, experiments: list):
        data = {}
        for user in users:
            for exp in experiments:
                acc_path = os.path.join(f'{self.cfg.dataset.path}/RawData/',f"acc_{exp}_{user}.txt")
                gyro_path = os.path.join(f'{self.cfg.dataset.path}/RawData/',f"gyro_{exp}_{user}.txt")
                
                if(os.path.exists(acc_path)):
                    acc_data = np.loadtxt(acc_path)
                    gyr_data = np.loadtxt(gyro_path)
                    data[(int(user[4:6]), int(exp[3:5]))] = np.concatenate((acc_data, gyr_data), axis=1)
                else:
                    continue

        data_stack = []
        window_length = 250
        shift = 125

        for stack in data:
            start = 0
            num_rows = len(data[stack])
            while start + window_length < num_rows:
                temp_stack = data[stack][start: start+window_length]
                data_stack.append(temp_stack)
                start += shift

        return np.array(data_stack, dtype=np.float32)
            

    def build_label(self, users: list, experiments: list):
        labels_txt = np.loadtxt(f"{self.cfg.dataset.path}/RawData/labels.txt")
        user_indices = [int(user[4:6]) for user in users]
        exp_indices = [int(exp[3:5]) for exp in experiments]
        useful_labels = []
        label_dict = {}

        #Filter label.txt to get the concerned mappings]
        for label in labels_txt:
            if int(label[0]) in exp_indices and int(label[1]) in user_indices:
                useful_labels.append(label) 

        for user in user_indices:
                for exp in exp_indices:
                    path = os.path.join(f"{self.cfg.dataset.path}/RawData/",f"acc_exp{exp:02d}_user{user:02d}.txt")
                    if(os.path.exists(path)):
                        label_dict[(user, exp)] = np.zeros((np.loadtxt(path)).shape[0], dtype=np.int_)
                    else:
                        continue


        for row in useful_labels:
            start = int(row[3])-1
            end = int(row[4])
            for idx in range(start,end):
                label_dict[int(row[1]),int(row[0])][idx] = int(row[2]) 

        label_stack = []
        window_length = 250
        shift = 125

        for stack in label_dict:
            start = 0
            num_rows = len(label_dict[stack])
            while start + window_length < num_rows:
                temp_stack = label_dict[stack][start: start+window_length]
                label_stack.append(temp_stack)
                start += shift
        label_stack = np.array(label_stack, dtype=np.int64)

        return np.array(label_stack, dtype=np.int64)



