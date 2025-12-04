import hydra
import torch
from datasets import get_dataset
from models import get_model
from trainer import Trainer
from evaluator import Evaluator
from preprocessing.util import preprocess_idrid
from models.vit.mae import MAE
from models.vit.vit import VisionTransformer
import torch.nn as nn

@hydra.main(version_base=None, config_path='config', config_name='default.yaml')
def main(cfg):

    # # Paths and device
    # checkpoint_path = "/Users/justicealuu/dl-lab-25w-team07/checkpoints/mae_pretrained.pt"
    # device = "cpu"  # or "cuda", "mps"

    # # Load checkpoint
    # checkpoint = torch.load(checkpoint_path, map_location=device)
    # vit = VisionTransformer()
    # # Initialize your MAE model
    # model = MAE(vit)  # make sure constructor matches your MAE

    # # Extract only encoder weights from checkpoint
    # encoder_state = {k.replace("encoder.", ""): v for k, v in checkpoint.items() if k.startswith("encoder.")}

    # # Load encoder weights
    # missing, unexpected = model.encoder.load_state_dict(encoder_state, strict=False)
    # print("Missing keys in encoder:", missing)
    # print("Unexpected keys in encoder:", unexpected)

    # # Figure out embedding dimension dynamically from one of the encoder layers
    # embed_dim = next(iter(encoder_state.values())).shape[1]  # assumes weights are [N, embed_dim]

    # # Replace head for binary classification
    # model.head = nn.Linear(embed_dim, 1)  # single logit for BCE
    # nn.init.trunc_normal_(model.head.weight, std=0.02)
    # if model.head.bias is not None:
    #     nn.init.zeros_(model.head.bias)

    # model.to(device)
    # print("Model ready for fine-tuning!")  
    # exit()
    ###########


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
    model = get_model(cfg, device)
    model.to(device)
    
    
    # x, y_true = next(iter(train_dataloader))
    # y_true = (y_true > 0).float().view(-1).to(device)
    # logits = model.forward_classifier(x.to(device))
    # print("logits.shape:", logits.shape)  # should be [32]
    # print("y_true.shape:", y_true.shape)  # should be [32]
    

    # Get Evaluator
    val_evaluator = Evaluator(cfg, eval_dataloader, model, device)

    trainer = Trainer(cfg,
                        train_dataloader,
                        model,
                        val_evaluator,
                        device,
                        ) #s
    if cfg.model.name == 'vit' and cfg.train_mode == 'pretrain':
        trainer.pretrain_mae()
    if cfg.train_mode in['finetune', 'transfer_learning']:
        trainer.train(train_layers="classifier", lr=1e-4, epochs=3)
        if cfg.model.name not in ['own_cnn', 'OwnCNN', 'vit']:
            trainer.train(train_layers="last_block", lr=1e-5, epochs=10)
    print(f"{cfg.model.name}.   {cfg.train_mode}")
    if not (cfg.model.name == 'vit' and cfg.train_mode == 'pretrain'):
        trainer.train(train_layers="all", lr=1e-5, epochs=cfg.epochs)
    



    # run_eval(cfg, model, device)



if __name__ == '__main__':
    main()
