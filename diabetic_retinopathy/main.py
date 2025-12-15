import hydra
import torch
from datasets import get_dataset
from models import get_model
from trainer import Trainer
from evaluator import Evaluator
from preprocessing.util import preprocess_idrid
from models.vit.mae import MAE
from models.vit.vit import VisionTransformer
import torch.nn as nn
from collections import Counter

import os
import shutil
import pandas as pd


@hydra.main(version_base=None, config_path='config', config_name='default.yaml')
def main(cfg):
    if torch.cuda.is_available():
        device = torch.device('cuda')
    elif torch.mps.is_available():
        device = torch.device('mps')
    else:
        device = torch.device('cpu')
    
    print(f"Using device: {device}")
    
    # Get Datasets
    train_dataset, train_dataloader = get_dataset(cfg, split='train')
    eval_dataset, eval_dataloader = get_dataset(cfg, split='eval')

    # Calculate class weights from training data
    print("\n" + "="*60)
    print("Analyzing class distribution...")
    print("="*60)
    
    # train_labels = []
    # for _, label in train_dataset:
    #     # Convert to binary (0 = no DR, 1 = any DR)
    #     train_labels.append(1 if label > 0 else 0)
    
    # class_counts = Counter(train_labels)
    # num_negative = class_counts[0]
    # num_positive = class_counts[1]
    
    # # Calculate positive weight to balance classes
    # pos_weight = torch.sqrt(torch.tensor([num_negative / num_positive])).to(device)
    
    # print(f"Class distribution:")
    # print(f"  Negative (no DR): {num_negative:,} ({num_negative/len(train_labels)*100:.1f}%)")
    # print(f"  Positive (any DR): {num_positive:,} ({num_positive/len(train_labels)*100:.1f}%)")
    # print(f"  Positive weight: {pos_weight.item():.3f}")
    # print(f"  (This will make the loss penalize false negatives {pos_weight.item():.1f}x more)")
    # print("="*60 + "\n")

    # Get Model - this creates MAE architecture
    print("\nCreating model...")
    model = get_model(cfg, device)
    
    if cfg.model.name == 'vit' and cfg.train_mode == 'finetune':
        # CRITICAL: Convert to classifier BEFORE creating optimizer
        print("\nConverting MAE to classifier...")
        model.convert_to_classifier(num_classes=1)
    
    # Move to device AFTER conversion
    print(f"Moving model to {device}...")
    model.to(device)
    

    print("\n" + "="*70)
    print("Parameter Verification")
    print("="*70)
    
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    
    print(f"Total parameters: {total_params:,}")
    print(f"Trainable parameters: {trainable_params:,}")
    
    if trainable_params != total_params:
        print(f"\n  WARNING: Not all parameters are trainable!")
        print(f"   {total_params - trainable_params:,} parameters are frozen")
        
        # Force unfreeze
        print("   Forcing all parameters to be trainable...")
        for param in model.parameters():
            param.requires_grad = True
        
        trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        print(f"   After unfreezing: {trainable_params:,} trainable")
    
    # Count by module
    encoder_params = sum(p.numel() for n, p in model.named_parameters() 
                        if 'encoder' in n and p.requires_grad)
    head_params = sum(p.numel() for n, p in model.named_parameters() 
                     if 'head' in n and p.requires_grad)
    
    print(f"\nParameter breakdown:")
    print(f"  Encoder: {encoder_params:,} trainable")
    print(f"  Head: {head_params:,} trainable")
    print("="*70 + "\n")

    # Get Evaluator
    val_evaluator = Evaluator(cfg, eval_dataloader, model, device)

    # Create trainer with class weights
    # The trainer will create the optimizer with ALL parameters
    trainer = Trainer(cfg,
                      train_dataloader,
                      model,
                      val_evaluator,
                      device,
                      pos_weight=None)  # Pass pos_weight
    
    # VERIFY: Check that optimizer has correct number of parameters
    # opt_param_count = sum(len(g['params']) for g in trainer.optimizer.param_groups)
    # print(f"\nOptimizer verification:")
    # print(f"  Parameters in optimizer: {opt_param_count}")
    # print(f"  Trainable in model: {sum(1 for p in model.parameters() if p.requires_grad)}")
    
    # if opt_param_count < 100:
    #     print(f"    CRITICAL ERROR: Optimizer only has {opt_param_count} parameters!")
    #     print(f"     Expected: ~154 parameters (152 encoder + 2 head)")
    #     print(f"     The encoder is NOT being trained!")
    #     raise RuntimeError("Optimizer doesn't contain encoder parameters!")
    
    # if cfg.model.name == 'vit' and cfg.train_mode == 'pretrain':
    #     trainer.pretrain_mae()
    # if cfg.train_mode in['finetune', 'transfer_learning']:
    #     trainer.train(train_layers="classifier", lr=1e-4, epochs=3)
    #     if cfg.model.name not in ['own_cnn', 'OwnCNN', 'vit']:
    #         trainer.train(train_layers="last_block", lr=1e-5, epochs=10)
    # print(f"{cfg.model.name}.   {cfg.train_mode}")
    if not (cfg.model.name == 'vit' and cfg.train_mode == 'pretrain'):
        trainer.train(train_layers="all", lr=1e-5, epochs=cfg.epochs)
    



    # run_eval(cfg, model, device)



if __name__ == '__main__':
    main()
