import hydra
import torch

from datasets import get_dataset
from models import get_model
from evaluator import Evaluator


@hydra.main(version_base=None, config_path='config', config_name='default.yaml')
def main(cfg):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    # Get Model
    model = get_model(cfg)
    model.to(device)

    run_eval(cfg, model, device)


def run_eval(cfg, model, device):

    _, test_dataloader = get_dataset(cfg, split='test')
    test_evaluator = Evaluator(cfg, test_dataloader, model, device)

    print("Running Evaluation")
    test_evaluator.eval()


if __name__ == '__main__':
    main()
