#!/bin/bash -l
 
# Slurm parameters
#SBATCH --job-name=test
#SBATCH --output=job_name-%j.%N.out
#SBATCH --time=1-00:00:00
#SBATCH --gpus=1
 

python3 /home/RUS_CIP/st178893/dl-lab-25w-team07/diabetic_retinopathy/main.py dataset.name=eyepacs dataset.path=/home/data/EyePACS/graham dataset.batch_size=32 model=basic_cnn model.dropout_rate=0.0 epochs=10 dataset.image_size=256 weight_decay=1 checkpoint_name=basic_cnn_eyepacs.pt
