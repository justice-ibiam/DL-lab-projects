import hydra
import torch
from datasets import get_dataset
from models import get_model
from trainer import Trainer
from evaluator import Evaluator
from eval import run_eval    
import os

@hydra.main(version_base=None, config_path="config", config_name="default.yaml")
def evaluate_accuracy(cfg):
    # for output in right terminal
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    os.chdir(hydra.utils.get_original_cwd())
  #  ckpt_path = "checkpoints/ckpt_final_epoch10.pt" #put into yaml file or give as an argument to gradcam() later, just trying to make it work first
  #  checkpoint = torch.load(ckpt_path, map_location=device, weights_only=False)
    model = get_model(cfg).to(device)
 #   model.load_state_dict(checkpoint["model_state"])
    model.eval()
    eval_dataset, eval_dataloader = get_dataset(cfg, split='test')
    val_evaluator = Evaluator(cfg, eval_dataloader, model, device)
    val_evaluator.eval()


if __name__ == '__main__':
    evaluate_accuracy()

