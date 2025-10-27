import torch


class Evaluator:
    def __init__(self, cfg, eval_loader, model, device):
        self.cfg = cfg
        self.eval_loader = eval_loader
        self.model = model
        self.device = device

    @torch.no_grad()
    def eval(self):
        # TODO: Initialization

        for step, (x, y_true) in enumerate(self.eval_loader):
            x, y_true = x.to(self.device), y_true.to(self.device)
            y_pred = self.model(x)

            # TODO: Compute metrics

        # TODO: Log metrics
