import hydra
import torch
from datasets import get_dataset
from models import get_model
from trainer import Trainer
from evaluator import Evaluator
import os



def train_single_model(cfg, model_name, ckpt_name, device):
    train_dataset, train_loader = get_dataset(cfg, split="train")
    eval_dataset, eval_loader = get_dataset(cfg, split="eval")

    model = get_model(cfg, model_name).to(device)
    evaluator = Evaluator(cfg, eval_loader, model, device)
    trainer = Trainer(cfg, train_loader, model, evaluator, device)

    print(f"\n Training {model_name} in 3 stages...")

    # Stage 1 — Train FC only
    trainer.train_stage(train_layers="fc", lr=1e-3, epochs=5, tag=ckpt_name + "_fc")

    # Stage 2 — Train last block + classifier
    trainer.train_stage(train_layers="last_block", lr=1e-5, epochs=10, tag=ckpt_name + "_lastblock")

    # Stage 3 — Fine-tune all layers
    trainer.train_stage(train_layers="all", lr=1e-6, epochs=5, tag=ckpt_name + "_all")

    print(f"✅ Finished training {model_name}")
    return os.path.join(cfg.checkpoint_dir, f"ckpt_{ckpt_name}_all_final_epoch5.pt")

@hydra.main(version_base=None, config_path='config', config_name='default.yaml')
def main(cfg):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


    model_list = {
        "efficientnet_b0": "efficientnet_b0_mse",
        "densenet121": "densenet121_mse",
        "resnet50": "resnet50_mse",
    }

    trained_checkpoints = []

    for model_name, ckpt_name in model_list.items():
        ckpt = train_single_model(cfg, model_name, ckpt_name, device)
        trained_checkpoints.append(ckpt)

    print("\n All models trained successfully!")
    print("Trained checkpoints:", trained_checkpoints)

    

    # run_eval(cfg, model, device)


if __name__ == '__main__':
    main()
