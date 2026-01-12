import optuna
import wandb
import torch
from hydra import compose, initialize
from omegaconf import OmegaConf

from trainer import Trainer
from evaluator import Evaluator
from datasets import get_dataset
from datasets.util import compute_class_weights
from models.util import get_model

def train(cfg):
    device = (
        torch.device("cuda") if torch.cuda.is_available()
        else torch.device("mps") if torch.mps.is_available()
        else torch.device("cpu")
    )

    train_dataset, train_loader = get_dataset(cfg, split="train")
    eval_dataset, eval_loader = get_dataset(cfg, split="eval")

    model = get_model(cfg).to(device)
    class_weights = compute_class_weights(train_loader, cfg)

    evaluator = Evaluator(cfg, eval_loader, model, device)
    trainer = Trainer(
        cfg,
        train_loader,
        model,
        evaluator,
        device,
        class_weights=class_weights,
    )

    return trainer.train(epochs=cfg.epochs, lr=cfg.lr)


def get_base_cfg():
    with initialize(config_path="config", version_base=None):
        return compose(
            config_name="default.yaml",
            overrides=[
                "model=lstm_cell",
                "dataset=hapt",
                "epochs=71",
                "lr=1e-4",
                "weight_decay=1e-4",
                "dataset.path=/Users/justicealuu/dl-lab-25w-team07/diabetic_retinopathy/data/HAPT Data Set",
                "dataset.num_classes=12",
                "model.name=lstm_cell",
                "log_interval=100",
            ],
        )

def objective(trial):
    run = wandb.init(
        project="har-bayesian-optimization",
        name=f"trial-{trial.number}",
        reinit=True,
    )

    try:
        lr = trial.suggest_float("lr", 1e-5, 1e-3, log=True)
        dropout = trial.suggest_float("dropout_rate", 0.1, 0.6)
        hidden_size = trial.suggest_categorical("hidden_size", [64, 128])
        num_layers = trial.suggest_int("num_layers", 1, 3)

        base_cfg = get_base_cfg()
        cfg = OmegaConf.merge(
            base_cfg,
            {
                "lr": lr,
                "model": {
                    "dropout_rate": dropout,
                    "hidden_size": hidden_size,
                    "num_layers": num_layers,
                },
            },
        )


        metrics = train(cfg)

        run.log({
            "val_accuracy": metrics["val_accuracy"],
            "val_loss": metrics["val_loss"],
            "val_f1": metrics.get("val_f1", 0.0),
        })

        return metrics["val_accuracy"]

    finally:
        run.finish()


if __name__ == "__main__":
    study = optuna.create_study(direction="maximize")
    study.optimize(objective, n_trials=30)

    print("\nBest hyperparameters:")
    print(study.best_params)

    print("\nBest validation accuracy:")
    print(study.best_value)
