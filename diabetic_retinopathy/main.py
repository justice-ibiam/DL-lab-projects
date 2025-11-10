import hydra
import torch
from datasets import get_dataset
from models import get_model
from trainer import Trainer
from evaluator import Evaluator



def train_single_model(cfg, model_name, ckpt_name, device):
    # Get Datasets
    train_dataset, train_dataloader = get_dataset(cfg, split='train')
    eval_dataset, eval_dataloader = get_dataset(cfg, split='eval')

    # Get Model
    model = get_model(cfg, model_name)
    model.to(device)

    # Get Evaluator
    val_evaluator = Evaluator(cfg, eval_dataloader, model, device)

    trainer = Trainer(cfg,
                      train_dataloader,
                      model,
                      val_evaluator,
                      device) #s

    trainer.train(train_layers="fc", lr=1e-3, epochs=5, tag=ckpt_name)
    trainer.train(train_layers="last_block", lr=1e-5, epochs=10, tag=ckpt_name)
    trainer.train(train_layers="all", lr=1e-6, epochs=5, tag=ckpt_name)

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
