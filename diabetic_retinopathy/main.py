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
from omegaconf import DictConfig
from omegaconf.base import ContainerMetadata, Metadata
from omegaconf.nodes import AnyNode
import typing
import collections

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

    checkpoint_path = "/Users/justicealuu/dl-lab-25w-team07/checkpoints/ckpt_final_epoch50.pt"

    safe_types = [
        DictConfig,
        ContainerMetadata,
        Metadata,
        AnyNode,
        typing.Any,
        dict,
        tuple,
        list,
        set,
        frozenset,
        collections.defaultdict,
    ]

    with torch.serialization.safe_globals(safe_types):
        checkpoint = torch.load(checkpoint_path, map_location=device)

    model.load_state_dict(checkpoint["model_state"])

    #freezing the base conv layer
    for param in model.base_layer.parameters():
        param.requires_grad = False

    #freezing the rest of the layers
    for param in model.conv_layers.parameters():
        param.requires_grad = False

    #unfreeze the classifier
    for layer in [model.lin_1, model.lin_2, model.lin_3]:
        for param in layer.parameters():
            param.requires_grad = True

    # Get Evaluator
    val_evaluator = Evaluator(cfg, eval_dataloader, model, device)

    trainer = Trainer(cfg,
                        train_dataloader,
                        model,
                        val_evaluator,
                        device,
                        pos_weight) #s
    trainer.train(epochs=5, lr=1e-4)

    for param in model.parameters():
        param.requires_grad = True

    print("Unfreezed all layers")

    trainer.train(epochs=25, lr=1e-5)

    



    # run_eval(cfg, model, device)



if __name__ == '__main__':
    main()
