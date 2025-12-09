import hydra
import torch
from datasets import get_dataset
from models import get_model
from multiclass_trainer import Trainer
from multiclass_evaluator import MultiClassEvaluator
from eval import run_eval, run_multiclass_eval
from torch.utils.data import ConcatDataset
from torch.utils.data import DataLoader
import wandb


@hydra.main(version_base=None, config_path='config', config_name='multiclass.yaml')
def main(cfg):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    

    wandb.init(
        project="dl-lab",
        name=None,  # None = W&B generiert Namen automatisch
        config={
            "lr": 1e-3,
            "batch_size": 16,
            "epochs": 15,
            "weight_decay": 1e-5,
            "dropout_rate": 0.2
        }
    )
    # Get Dataloaaders
    _, train_dataloader = get_dataset(cfg, split= 'train')
    _, eval_dataloader= get_dataset(cfg, split='val')

    # Get Model
#    ckpt_path = "checkpoints/ckpt_final_epoch5.pt" #put into yaml file or give as an argument to gradcam() later, just trying to make it work first
 #   checkpoint = torch.load(ckpt_path, map_location=device, weights_only=False)
 #   ckpt_path = "checkpoints/86percent_basic.pt" #put into yaml file or give as an argument to gradcam() later, just trying to make it work first
    model = get_model(cfg).to(device)
   # ckpt_path = "checkpoints/multiclass_second_run.pt" #put into yaml file or give as an argument to gradcam() later, just trying to make it work first
   # checkpoint = torch.load(ckpt_path, map_location=device, weights_only=False)
    #model.load_state_dict(checkpoint["model_state"])

    # Get Evaluator
    val_evaluator = MultiClassEvaluator(cfg, eval_dataloader, model, device)

    trainer = Trainer(cfg,
                      train_dataloader,
                      model,
                      val_evaluator,
                      device) 

    trainer.train()
    

    run_multiclass_eval(cfg, model, device)



if __name__ == '__main__':
    main()
