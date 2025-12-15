import hydra
import torch
from datasets import get_dataset
from models import get_model
from trainer import Trainer
from evaluator import Evaluator
from preprocessing.util import preprocess_idrid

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
    model = get_model(cfg, device)
    model.to(device)
    if cfg.model.name == "BasicCNN":
        if cfg.dataset.name == "IDRID":
            ckpt_path = cfg.checkpoint_path
            checkpoint = torch.load(ckpt_path, map_location=device, weights_only=False)
            model.load_state_dict(checkpoint["model_state"])

    # Get Evaluator
    val_evaluator = Evaluator(cfg, eval_dataloader, model, device)

    trainer = Trainer(cfg,
                        train_dataloader,
                        model,
                        val_evaluator,
                        device,
                        pos_weight) #s
    if cfg.train_mode in['finetune', 'transfer_learning']:
        trainer.train(train_layers="classifier", lr=1e-3, epochs=cfg.finetune_epochs)
        if cfg.model.name not in ['own_cnn', 'OwnCNN']:
            trainer.train(train_layers="last_block", lr=1e-5, epochs=cfg.finetune_epochs*2)
    trainer.train(train_layers="all", lr=cfg.lr, epochs=cfg.epochs)
    



    # run_eval(cfg, model, device)



if __name__ == '__main__':
    main()
