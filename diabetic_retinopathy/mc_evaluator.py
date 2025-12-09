import torch
import torch.nn as nn


class MCEvaluator:
    def __init__(self, model, dataloader, criterion, device, mc_samples=20):
        self.model = model
        self.dataloader = dataloader
        self.criterion = criterion
        self.device = device
        self.mc_samples = mc_samples

    # activate dropout layers even in eval()
    def enable_mc_dropout(self):
        for m in self.model.modules():
            if isinstance(m, nn.Dropout):
                m.train()

    @torch.no_grad()
    def mc_forward(self, x):
        self.model.eval()
        self.enable_mc_dropout()  # <- important!

        logits_list = []
        for _ in range(self.mc_samples):
            logits = self.model(x)            # [B,C]
            logits_list.append(logits.unsqueeze(0))

        logits_mc = torch.cat(logits_list, dim=0) # [T,B,C]
        mean_logits = logits_mc.mean(dim=0)       # [B,C]

        return logits_mc, mean_logits


    @torch.no_grad()
    def eval(self):
        self.model.eval()

        total_loss = 0.0
        correct = 0
        total = 0

        all_unc = []

        for x, y_true in self.dataloader:
            x = x.to(self.device)
            y_true = y_true.to(self.device)

            # run MC samples
            logits_mc, mean_logits = self.mc_forward(x)

            # BCEWithLogitsLoss
            if isinstance(self.criterion, nn.BCEWithLogitsLoss):
                loss = self.criterion(mean_logits, y_true.float())
                probs_mc = torch.sigmoid(logits_mc)
                probs_mean = torch.sigmoid(mean_logits)

                preds = (probs_mean > 0.5).long()
                correct += (preds == y_true).sum().item()
                total += y_true.numel()

            # CrossEntropyLoss
            elif isinstance(self.criterion, nn.CrossEntropyLoss):
                loss = self.criterion(mean_logits, y_true.long())
                probs_mc = torch.softmax(logits_mc, dim=-1)
                probs_mean = torch.softmax(mean_logits, dim=-1)

                preds = probs_mean.argmax(dim=1)
                correct += (preds == y_true).sum().item()
                total += y_true.size(0)

            total_loss += loss.item()

            # uncertainty = variance over MC samples
            var = probs_mc.var(dim=0).mean(dim=1)  # [B]
            all_unc.append(var.cpu())

        avg_loss = total_loss / len(self.dataloader)
        accuracy = correct / total
        mean_unc = torch.cat(all_unc).mean().item()

        return {
            "loss": avg_loss,
            "accuracy": accuracy,
            "mean_uncertainty": mean_unc,
        }
