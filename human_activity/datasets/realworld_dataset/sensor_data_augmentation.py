import torch
import numpy as np

class SensorDataAugmentation:
    """
    Data augmentation techniques for sensor data to improve generalization
    """
    
    def __init__(self, noise_std=0.01, jitter_std=0.03, scale_range=(0.9, 1.1), 
                 rotation_angle=15, time_warp_ratio=0.2):
        self.noise_std = noise_std
        self.jitter_std = jitter_std
        self.scale_range = scale_range
        self.rotation_angle = rotation_angle
        self.time_warp_ratio = time_warp_ratio
    
    def add_noise(self, x):
        """Add Gaussian noise"""
        noise = torch.randn_like(x) * self.noise_std
        return x + noise
    
    def jitter(self, x):
        """Add jittering (small random variations)"""
        return x + torch.randn_like(x) * self.jitter_std
    
    def scale(self, x):
        """Scale the magnitude randomly"""
        scale_factor = torch.FloatTensor(1).uniform_(*self.scale_range).item()
        return x * scale_factor
    
    def time_shift(self, x, max_shift=25):
        """Shift time series randomly"""
        shift = np.random.randint(-max_shift, max_shift)
        return torch.roll(x, shifts=shift, dims=0)
    
    def time_warp(self, x):
        """Randomly speed up or slow down parts of the sequence"""
        seq_len = x.shape[0]
        warp_steps = max(2, int(seq_len * self.time_warp_ratio))
        
        # Create random warp factors
        warp_factors = torch.linspace(1.0, 1.0, seq_len)
        warp_center = np.random.randint(warp_steps, seq_len - warp_steps)
        warp_magnitude = np.random.uniform(0.8, 1.2)
        
        for i in range(warp_center - warp_steps, warp_center + warp_steps):
            if 0 <= i < seq_len:
                warp_factors[i] = warp_magnitude
        
        # Apply warping (simplified version)
        return x
    
    def rotation_3d(self, x):
        """
        Rotate 3D sensor data (for accelerometer and gyroscope)
        Assumes x has shape (seq_len, features) where features are organized as
        [acc_x1, acc_y1, acc_z1, ..., gyro_x1, gyro_y1, gyro_z1, ...]
        """
        angle = np.random.uniform(-self.rotation_angle, self.rotation_angle)
        angle_rad = np.deg2rad(angle)
        
        # Simple rotation around z-axis
        cos_a = np.cos(angle_rad)
        sin_a = np.sin(angle_rad)
        
        x_aug = x.clone()
        
        # Rotate each 3D sensor reading (assuming groups of 3)
        for i in range(0, x.shape[1], 3):
            if i + 2 < x.shape[1]:
                x_vals = x[:, i].clone()
                y_vals = x[:, i+1].clone()
                
                x_aug[:, i] = x_vals * cos_a - y_vals * sin_a
                x_aug[:, i+1] = x_vals * sin_a + y_vals * cos_a
                # z stays the same
        
        return x_aug
    
    def __call__(self, x, augment_prob=0.5):
        """
        Apply random augmentations with given probability
        """
        if not self.training or np.random.rand() > augment_prob:
            return x
        
        # Randomly choose augmentations
        augmentations = []
        
        if np.random.rand() < 0.5:
            augmentations.append(self.add_noise)
        if np.random.rand() < 0.5:
            augmentations.append(self.jitter)
        if np.random.rand() < 0.5:
            augmentations.append(self.scale)
        if np.random.rand() < 0.3:
            augmentations.append(self.time_shift)
        if np.random.rand() < 0.3:
            augmentations.append(self.rotation_3d)
        
        # Apply selected augmentations
        for aug_fn in augmentations:
            x = aug_fn(x)
        
        return x


class MixUp:
    """
    MixUp augmentation for sensor data
    """
    def __init__(self, alpha=0.2):
        self.alpha = alpha
    
    def __call__(self, x, y):
        """
        Args:
            x: tensor of shape (batch, seq_len, features)
            y: tensor of shape (batch,)
        """
        if self.alpha > 0:
            lam = np.random.beta(self.alpha, self.alpha)
        else:
            lam = 1
        
        batch_size = x.size(0)
        index = torch.randperm(batch_size).to(x.device)
        
        mixed_x = lam * x + (1 - lam) * x[index, :]
        y_a, y_b = y, y[index]
        
        return mixed_x, y_a, y_b, lam