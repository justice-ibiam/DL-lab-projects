#!/bin/bash -l
 
# Slurm parameters
#SBATCH --job-name=test
#SBATCH --output=job_name-%j.%N.out
#SBATCH --time=1-00:00:00
#SBATCH --gpus=1

python3 visualization/guided_backprop.py dataset.name=idrid model=basic_cnn dataset.image_size=256 checkpoint_path=checkpoints/86perccent_basic.pt
