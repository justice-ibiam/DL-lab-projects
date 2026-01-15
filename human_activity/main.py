import hydra
import torch
from datasets import get_dataset
from models.util import get_model
from trainer import Trainer
from evaluator import Evaluator
from datasets.util import compute_class_weights
from eval import run_eval
# from preprocessing.util import preprocess_idrid

@hydra.main(version_base=None, config_path='config', config_name='default.yaml')
def main(cfg):  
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
    # if cfg.train_mode in['finetune', 'transfer_learning']:
    #     trainer.train(train_layers="classifier", lr=1e-3, epochs=5)
    #     if cfg.model.name not in ['own_cnn', 'OwnCNN']:
    #         trainer.train(train_layers="last_block", lr=1e-5, epochs=10)
    trainer.train( epochs=cfg.epochs, lr=1e-4)
    



    run_eval(cfg, model, device)



if __name__ == '__main__':
    main()
