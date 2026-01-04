import hydra
from itertools import product
from trainer import Trainer
from hyperparameter_optimization.utils import log_result
from evaluator import Evaluator
from datasets.util import compute_class_weights
import torch
from datasets import get_dataset
from models.util import get_model




@hydra.main(version_base=None, config_path='config', config_name='default.yaml')
def main(cfg):
    param_grid = {
        "hidden_size": [32, 64, 128],
        "num_layers": [1, 2],
        "dropout": [0.3, 0.5],
        "lr": [1e-3, 1e-4],
    }
    configs = list(product(*param_grid.values()))

    for hidden_size, num_layers, dropout, lr in configs:
        cfg.model.hidden_size = hidden_size
        cfg.model.num_layers = num_layers
        cfg.model.dropout_rate = dropout
        cfg.lr = lr

        if torch.cuda.is_available():
            device = torch.device('cuda')
        elif torch.mps.is_available():
            device = torch.device('mps')
        else:
            device = torch.device('cpu')
        
        # Get Datasets
        train_dataset, train_dataloader = get_dataset(cfg, split='train')
        eval_dataset, eval_dataloader = get_dataset(cfg, split='eval')


        # Get Model
        model = get_model(cfg)
        model.to(device)

        
        class_weights = compute_class_weights(train_dataloader, cfg)

        # Get Evaluator
        val_evaluator = Evaluator(cfg, eval_dataloader, model, device)

        trainer = Trainer(cfg,
                            train_dataloader,
                            model,
                            val_evaluator,
                            device,
                            class_weights=class_weights
                            ) #s


        metrics = trainer.train(epochs=cfg.epochs, lr=cfg.lr)

        log_result(metrics, cfg)


if __name__ == '__main__':
    main()

