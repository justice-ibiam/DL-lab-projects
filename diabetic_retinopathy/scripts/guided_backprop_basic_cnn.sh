#!/bin/bash -l
 
# Slurm parameters
#SBATCH --job-name=test
#SBATCH --output=job_name-%j.%N.out
#SBATCH --time=1-00:00:00
#SBATCH --gpus=1

python3 /home/RUS_CIP/st178893/dl-lab-25w-team07/diabetic_retinopathy/visualization/guided_backprop.py dataset=idrid model=basic_cnn dataset.image_size=256 checkpoint_path=checkpoints/basic_cnn_idrid.pt
