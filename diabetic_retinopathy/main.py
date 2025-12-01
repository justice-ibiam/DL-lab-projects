import hydra
import torch
from datasets import get_dataset
from models import get_model
from trainer import Trainer
from evaluator import Evaluator
from eval import run_eval
from torch.utils.data import ConcatDataset
from torch.utils.data import DataLoader
#import wandb


@hydra.main(version_base=None, config_path='config', config_name='default.yaml')
def main(cfg):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    

#    wandb.init(
 #       project="dl-lab",
  #      name=None,  # None = W&B generiert Namen automatisch
   #     config={
    #        "lr": 1e-3,
     #       "batch_size": 64,
      #      "epochs": 10,
       # }
   # )

    # Get Dataloaaders
    _, train_dataloader = get_dataset(cfg, split = 'train')
    _, eval_dataloader = get_dataset(cfg, split = 'val')

    # Get Model
    #ckpt_path = "checkpoints/ckpt_final_epoch5.pt" #put into yaml file or give as an argument to gradcam() later, just trying to make it work first
    #checkpoint = torch.load(ckpt_path, map_location=device, weights_only=False)
    model = get_model(cfg).to(device)
    #model.load_state_dict(checkpoint["model_state"])
    model.to(device)

    # Get Evaluator
    val_evaluator = Evaluator(cfg, eval_dataloader, model, device)

    trainer = Trainer(cfg,
                      train_dataloader,
                      model,
                      val_evaluator,
                      device) #s

    trainer.train(mode="fc")
    trainer.train(lr=1e-5)
    

    run_eval(cfg, model, device)



if __name__ == '__main__':
    main()
