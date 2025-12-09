import hydra
import torch
from datasets import get_dataset
from models import get_model
from trainer import Trainer
from evaluator import Evaluator
from multiclass_evaluator import MultiClassEvaluator
from eval import run_eval    
import os

@hydra.main(version_base=None, config_path="config", config_name="multiclass.yaml")
def evaluate_accuracy(cfg):
    # for output in right terminal
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    os.chdir(hydra.utils.get_original_cwd())
    ckpt_path = "checkpoints/86percent_basic.pt" #put into yaml file or give as an argument to gradcam() later, just trying to make it work first
    checkpoint = torch.load(ckpt_path, map_location=device, weights_only=False)
    model = get_model(cfg, ckpt_path).to(device)
    model.load_state_dict(checkpoint["model_state"])
    model.eval()
    enable_mc_dropout(model)
    mc_predict(model, )
    eval_dataset, eval_dataloader = get_dataset(cfg, split='test')
    val_evaluator = Evaluator(cfg, eval_dataloader, model, device)
    val_evaluator.eval()

def enable_mc_dropout(model):
    for m in model.modules():
        if isinstance(m, torch.nn.Dropout):
            m.train()

@torch.no_grad()
def mc_predict(model, x, mc_samples=30):
    model.eval()
    enable_mc_dropout(model)

    preds = []
    for _ in range(mc_samples):
        preds.append(model(x))
    preds = torch.stack(preds)     # [samples, batch, classes]

    return preds.mean(0), preds.std(0)
