#!/bin/bash -l
 
# Slurm parameters
#SBATCH --job-name=gc
#SBATCH --output=job_name-%j.%N.out
#SBATCH --time=1-00:00:00
#SBATCH --gpus=1
 
# Run your python code
python3 gradcam.py