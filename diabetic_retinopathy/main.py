import hydra
import torch
from datasets import get_dataset
from models import get_model
from trainer import Trainer
from evaluator import Evaluator
from eval import run_eval
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
from datasets.eyepacs.dataset import EYEPACS

@hydra.main(version_base=None, config_path='config', config_name='default.yaml')
def main(cfg):  
    if torch.cuda.is_available():
        device = torch.device('cuda')
    elif torch.mps.is_available():
        device = torch.device('mps')
    else:
        device = torch.device('cpu')
    # Get Datasets
    train_dataset, train_dataloader, pos_weight = get_dataset(cfg, split='train')
    eval_dataset, eval_dataloader, _ = get_dataset(cfg, split='eval')


    # Get Model
    model = get_model(cfg)
    model.to(device)

    # Get Evaluator
    val_evaluator = Evaluator(cfg, eval_dataloader, model, device)

    trainer = Trainer(cfg,
                        train_dataloader,
                        model,
                        val_evaluator,
                        device,
                        pos_weight) #s

    trainer.train()



    # run_eval(cfg, model, device)



if __name__ == '__main__':
    main()
