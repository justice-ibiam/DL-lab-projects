class Trainer:
    def __init__(self, cfg, train_loader, model, evaluator, device):
        self.cfg = cfg
        self.train_loader = train_loader
        self.model = model
        self.evaluator = evaluator
        self.device = device

        self.log_interval = cfg.log_interval
        self.eval_interval = cfg.eval_interval
        self.epochs = cfg.epochs

        # TODO:
        self.optimizer = ...

    def train(self):
        # TODO: Initialization

        for epoch in range(self.epochs):
            for step, (x, y_true) in enumerate(self.train_loader):
                x, y_true = x.to(self.device), y_true.to(self.device)
                y_pred = self.model(x)

                # TODO:
                loss = ...

                # TODO: Optimizer step

                if step % self.log_interval == 0:
                    # TODO: Logging
                    pass

            if epoch % self.eval_interval == 0:
                # TODO: Evaluate on validation set
                pass
