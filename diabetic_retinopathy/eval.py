import hydra
import torch

from datasets import get_dataset
from models import get_model
from evaluator import Evaluator
from multiclass_evaluator import MultiClassEvaluator
import numpy
import os


@hydra.main(version_base=None, config_path='config', config_name='default.yaml')
def main(cfg):

    from omegaconf import DictConfig
    from omegaconf.base import ContainerMetadata
    import torch.serialization

    # allow Hydra config objects to be unpickled
    torch.serialization.add_safe_globals([DictConfig, ContainerMetadata])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    # Load checkpoint if provided
    checkpoint_path = getattr(cfg, "checkpoint_dir", None)
    model = get_model(cfg)
    model.to(device)

    # Load checkpoint if provided
    checkpoint_path = getattr(cfg, "checkpoint_dir", None)
    if checkpoint_path is not None and os.path.exists(checkpoint_path):
        print(f"Loading checkpoint from: {checkpoint_path}")

        checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)

        # Handle different checkpoint structures
        if "model_state_dict" in checkpoint:
            model.load_state_dict(checkpoint["model_state_dict"])
        elif "model_state" in checkpoint:  # <-- your case
            model.load_state_dict(checkpoint["model_state"])
        elif isinstance(checkpoint, dict):
            # try to filter only weight keys
            possible_keys = [k for k in checkpoint.keys() if "weight" in k or "bias" in k]
            if possible_keys:
                model.load_state_dict(checkpoint)
            else:
                raise RuntimeError("Checkpoint dict doesn't contain recognizable model weights.")
        else:
            model.load_state_dict(checkpoint)

        print("Loaded model weights successfully.")
    else:
        print("No valid checkpoint found, evaluating base model.")



    
    # Get Model
    # model = get_model(cfg)
    # model.to(device)

    run_eval(cfg, model, device)


def run_eval(cfg, model, device):

    _, test_dataloader = get_dataset(cfg, split='test')
    # for x, y_true in test_dataloader:
    #     y_pred = model(x.to(device))
    #     print("pred:", y_pred[:10].detach().cpu().numpy(), "true:", y_true[:10].numpy())
    #     break
    # exit()
    test_evaluator = Evaluator(cfg, test_dataloader, model, device)

    print("Running Evaluation")
    test_evaluator.eval()


def run_multiclass_eval(cfg, model, device):

    _, test_dataloader = get_dataset(cfg, split='test')
    # for x, y_true in test_dataloader:
    #     y_pred = model(x.to(device))
    #     print("pred:", y_pred[:10].detach().cpu().numpy(), "true:", y_true[:10].numpy())
    #     break
    # exit()
    test_evaluator = MultiClassEvaluator(cfg, test_dataloader, model, device)

    print("Running Evaluation")
    test_evaluator.eval()


if __name__ == '__main__':
    main()