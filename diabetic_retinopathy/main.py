import hydra
import torch
from datasets import get_dataset
from models import get_model
from trainer import Trainer
from evaluator import Evaluator
from eval import run_eval
from torch.utils.data import ConcatDataset
from torch.utils.data import DataLoader
import wandb


@hydra.main(version_base=None, config_path='config', config_name='default.yaml')
def main(cfg):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    

    wandb.init(
        project="dl-lab",
        name=None,  # None = W&B generiert Namen automatisch
        config={
            "lr": 1e-4,
            "batch_size": 64,
            "epochs": 10,
            "weight_decay": 1e-1,
            "only_fc": 0,
            "dropout_rate": 0.33
        }
    )

    # Get Dataloaaders
    # Get Datasets with label 0 (5*126)
    train_dataset_label0, _ = get_dataset(cfg, split='train', class_filter=0)
    # Get Datasets with label 1 (3*204)
    train_dataset_label1, _ = get_dataset(cfg, split='train', class_filter=1)

    combined_dataset = ConcatDataset([train_dataset_label0, train_dataset_label0, train_dataset_label0, train_dataset_label0,
                                      train_dataset_label0, train_dataset_label1, train_dataset_label1, train_dataset_label1])
    eval_dataset, eval_dataloader = get_dataset(cfg, split='eval')
    train_dataloader = DataLoader(combined_dataset, batch_size=cfg.dataset.batch_size, shuffle=True)

    # Get Model
    #ckpt_path = "checkpoints/ckpt_final_epoch5.pt" #put into yaml file or give as an argument to gradcam() later, just trying to make it work first
    #checkpoint = torch.load(ckpt_path, map_location=device, weights_only=False)
    ckpt_path = "checkpoints/pretrained_on_eyepacs.pt" #put into yaml file or give as an argument to gradcam() later, just trying to make it work first
    checkpoint = torch.load(ckpt_path, map_location=device, weights_only=False)
    model = get_model(cfg).to(device)
    model.load_state_dict(checkpoint["model_state"])
    model.load_state_dict(checkpoint["model_state"])
    model.to(device)

    # Get Evaluator
    val_evaluator = Evaluator(cfg, eval_dataloader, model, device)

    trainer = Trainer(cfg,
                      train_dataloader,
                      model,
                      val_evaluator,
                      device) #s

    trainer.train()
    

    run_eval(cfg, model, device)



if __name__ == '__main__':
    main()
