import wandb
from omegaconf import OmegaConf


def log_result(hparams, metrics):
    if not isinstance(metrics, dict):
        metrics = OmegaConf.to_container(metrics, resolve=True)
    wandb.init(project="har-grid-search", config=hparams)
    wandb.log(metrics)
    wandb.finish()