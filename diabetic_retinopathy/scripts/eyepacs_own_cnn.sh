#!/bin/bash -l
 
# Slurm parameters
#SBATCH --job-name=test
#SBATCH --output=job_name-%j.%N.out
#SBATCH --time=1-00:00:00
#SBATCH --gpus=1
 

# Activate your virtual environment
source venv/bin/activate

# Move to project directory
cd "$(dirname "$0")/.."

python3 main.py dataset.name=eyepacs dataset.path=/home/data/EyePACS/graham dataset.batch_size=32 model=own_cnn model.dropout_rate=0.2 epochs=50 dataset.image_size=256 checkpoint_name=eyepacs_own_cnn.pt 
BASE_DIR="$(cd "$(dirname "$0")/.." && pwd)"

# venv aktivieren
source "$BASE_DIR/venv/bin/activate"

# main.py mit absolutem Pfad starten
python3 "$BASE_DIR/main.py" dataset.name=eyepacs dataset.path=/home/data/EyePACS/graham dataset.batch_size=32 model=own_cnn model.dropout_rate=0.2 epochs=50 dataset.image_size=256 checkpoint_name=eyepacs_own_cnn.pt  
