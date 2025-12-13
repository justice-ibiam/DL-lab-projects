#!/bin/bash -l
 
# Slurm parameters
#SBATCH --job-name=test
#SBATCH --output=job_name-%j.%N.out
#SBATCH --time=1-00:00:00
#SBATCH --gpus=1

python3 /home/RUS_CIP/st196354/dl-lab-25w-team07/diabetic_retinopathy/main.py dataset.name=eyepacs dataset.path=/home/data/EyePACS/graham dataset.batch_size=32 model=basic_cnn model.dropout_rate=0.2 epochs=50 dataset.image_size=256 
