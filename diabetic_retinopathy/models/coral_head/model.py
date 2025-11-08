import torch
import torch.nn as nn
import torch.nn.functional as F

class CoralHead(nn.Module):
    def __init__(self, in_features, num_classes):
        super().__init__()
        self.fc = nn.Linear(in_features, num_classes - 1)
        nn.init.xavier_uniform_(self.fc.weight)
        nn.init.zeros_(self.fc.bias)

    def forward(self, x):
        return self.fc(x)

    def predict(self, logits):
        # Convert logits → ordinal class predictions
        prob = torch.sigmoid(logits)
        return torch.sum(prob > 0.5, dim=1)
