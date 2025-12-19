import hydra
import torch
from datasets import get_dataset
#from models import get_model
from trainer import Trainer
from evaluator import Evaluator
from datasets.hapt.dataset import HAPT

@hydra.main(version_base=None, config_path='config', config_name='default.yaml')
def main(cfg):  
    if torch.cuda.is_available():
        device = torch.device('cuda')
    elif torch.mps.is_available():
        device = torch.device('mps')
    else:
        device = torch.device('cpu')
    
    # Get Datasets
    dataset = HAPT(cfg, "val")
    print(dataset.users)
    print(dataset.data[0])
    print(dataset.labels[0])



if __name__ == '__main__':
    main()
