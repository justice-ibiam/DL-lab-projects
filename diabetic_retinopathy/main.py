import hydra
import torch
from datasets import get_dataset
from models import get_model
from trainer import Trainer
from evaluator import Evaluator
from eval import run_eval
from torch.utils.data import ConcatDataset
from torch.utils.data import DataLoader



@hydra.main(version_base=None, config_path='config', config_name='default.yaml')
def main(cfg):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    # Get Datasets
    
    train_dataset, train_dataloader = get_dataset(cfg, split='train')
    train_dataloader.to(device)
    all_labels = [] #check if splitting labels worked
    for _, y in train_dataloader:
        all_labels.append(y)
        labels = torch.cat(all_labels)

        num_pos = (labels == 1).sum().item()
        num_neg = (labels == 0).sum().item()

    print(f"Positive: {num_pos}, Negative: {num_neg}")
    eval_dataset, eval_dataloader = get_dataset(cfg, split='eval')

    # Get Model
    model = get_model(cfg)
    model.to(device)

    # Get Evaluator
    val_evaluator = Evaluator(cfg, eval_dataloader, model, device)

    trainer = Trainer(cfg,
                      train_dataloader,
                      model,
                      val_evaluator,
                      device) #s

    trainer.train(train_layers="fc", lr=1e-3, epochs=30)#accuracy still increased strongly from epoch 4 to epoch 5
    trainer.train(train_layers="last_block", lr=1e-5, epochs=10)
    trainer.train(train_layers="all", lr=1e-6, epochs=5)
    

    # run_eval(cfg, model, device)



if __name__ == '__main__':
    main()
