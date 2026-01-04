import csv
import os
import wandb
from omegaconf import OmegaConf

FILE = "grid_search_results.csv"

# def log_result(hparams, metrics):
#     row = {**hparams, **metrics}
#     file_exists = os.path.exists(FILE)

#     with open(FILE, "a", newline="") as f:
#         writer = csv.DictWriter(f, fieldnames=row.keys())
#         if not file_exists:
#             writer.writeheader()
#         writer.writerow(row)

def log_result(hparams, metrics):
    if not isinstance(metrics, dict):
        metrics = OmegaConf.to_container(metrics, resolve=True)
    wandb.init(project="har-grid-search", config=hparams)
    wandb.log(metrics)
    wandb.finish()