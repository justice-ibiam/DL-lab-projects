# Team 07
- Justice Aluu (st196354)
- Kevin Hamann (st178893)


##  Overview

Diabetic retinopathy is a diabetes complication that can lead to vision loss if not detected early.  
This project explores the effectiveness of modern CNN architectures for automated DR detection using retinal fundus images.

Key objectives:
- Implement and CNN models to detect referrable DR
- Compare performance across architectures
- Implement and ensemble method using different models

---

##  Models Implemented

- **Basic CNN**
  - Designed from scratch
  - Pretrained with EyePAC dataset and finetuned IDRID dataset
- **ResNet50**
  - Transfer learning with residual connections
- **DenseNet121**
  - Dense feature reuse for improved gradient flow
- **EfficientNet-B0**
  - Optimized accuracy–efficiency trade-off


## Dataset

- **Type:** Retinal fundus images
- **Task:** Binary classification (DR vs Non-DR)
- **Source:** IDRID dataset, EyePAC dataset
- **Preprocessing:**
  - Image resizing
  - Normalization
  - Data augmentation (rotation, flipping, etc.)


---

## Project Structure
├── config/                  # Experiment and model configuration files (YAML)
│   ├── dataset/             # Dataset-specific configurations
│   ├── models/              # Model-specific configurations
│   └── default.yaml         # Global default configuration
│
├── data/                    # Raw datasets (excluded from version control)
│   ├── EyePACS/
│   └── IDRID/
│       ├── images/
│       ├── train.csv
│       ├── val.csv
│       └── test.csv
│
├── datasets/                # Dataset loader implementations
│   ├── eyepacs.py
│   └── idrid.py
│
├── preprocessing/           # Image preprocessing pipelines
│   └── ben_graham.py        # Ben Graham retinal preprocessing
│
├── losses/                  # Custom loss functions
│   └── focal_loss.py
│
├── models/                  # Model architectures
│   ├── custom_cnn.py
│   ├── resnet50.py
│   ├── densenet121.py
│   └── efficientnetb0.py
│
├── visualization/           # Model explainability & interpretability tools
│   ├── cam.py               # Class Activation Mapping (CAM)
│   ├── gradcam.py           # Grad-CAM
│   ├── guided_backprop.py   # Guided Backpropagation
│   └── guided_gradcam.py    # Guided Grad-CAM
│
├── scripts/                 # Batch scripts for running experiments (excluded from version control)
│   ├── eyepacs_own_cnn.sh
│   ├── eyepacs_pretrained_basic_cnn.sh
│   ├── finetuning_basic_cnn_on_IDRID.sh
│   ├── gradcam_basic_cnn.sh
│   ├── guided_backprop_basic_cnn.sh
│   └── guided_gradcam_basic_cnn.sh
│
├── main.py                  # Training entry point
├── eval.py                  # Evaluation script
├── evaluator.py             # Evaluation utilities and metrics
├── README.md
└── requirements.txt

## Experiment Scripts

The `scripts/` directory contains batch scripts for running and reproducing experiments,
such as training multiple models or evaluating trained checkpoints.

## How to run code
Training: Run the different .sh files to train the different available models, and hyperparameters can be adjusted in the .sh files
Evaluation: To evaluate the model on a test set,
Visualization: 
- General remarks:
The folder visualization contains the implementations for multiple visualization techniques.
All of them are applied to the second image of the test split of IDRID, as an example. The decision and actual label are only shown
in gradcam, not in the others.The .sh files for running code on the gpu.server are all in the folder scripts. To run it on the server, run the respective .sh file with the correct model name.
- GradCAM: 
The gradcam.py file uses cam.py to compute the gradients and saves an image with decision, label and the
computed gradCAM, overlayed with the original image. 
- Guided backpropagation:
T


## Results 
TODO
