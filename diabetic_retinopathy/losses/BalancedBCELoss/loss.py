import torch
import torch.nn as nn
import os
import time
import numpy as np


class BalancedBCELoss(nn.Module):
    """BCE Loss with distribution regularization - prevents all-positive predictions"""
    
    def __init__(self, pos_weight, target_pos_rate=0.196, reg_strength=1.0):
        super().__init__()
        self.bce = nn.BCEWithLogitsLoss(pos_weight=pos_weight, reduction='mean')
        self.target_pos_rate = target_pos_rate
        self.reg_strength = reg_strength
        
        print(f"✓ Using BalancedBCELoss with distribution regularization:")
        print(f"  pos_weight: {pos_weight.item():.3f}")
        print(f"  target_pos_rate: {target_pos_rate:.3f}")
        print(f"  regularization_strength: {reg_strength:.3f}")
        print(f"  → Will penalize predictions far from {target_pos_rate*100:.1f}% positive\n")
    
    def forward(self, logits, targets):
        # Standard BCE loss
        bce_loss = self.bce(logits, targets)
        
        # Distribution regularization penalty
        probs = torch.sigmoid(logits)
        pred_pos_rate = probs.mean()
        distribution_penalty = (pred_pos_rate - self.target_pos_rate) ** 2
        
        # Combined loss
        total_loss = bce_loss + self.reg_strength * distribution_penalty
        
        return total_loss