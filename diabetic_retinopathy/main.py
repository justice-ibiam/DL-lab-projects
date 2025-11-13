import hydra
import torch
from datasets import get_dataset
from models import get_model
from trainer import Trainer
from evaluator import Evaluator
from eval import run_eval



@hydra.main(version_base=None, config_path='config', config_name='default.yaml')
def main(cfg):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    # Get Datasets
    train_dataset, train_dataloader = get_dataset(cfg, split='train')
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

    trainer.train(train_layers="classifier", lr=1e-3, epochs=5)
    trainer.train(train_layers="last_block", lr=1e-5, epochs=10)
    trainer.train(train_layers="all", lr=1e-6, epochs=5)
    

    # run_eval(cfg, model, device)



if __name__ == '__main__':
    main()
