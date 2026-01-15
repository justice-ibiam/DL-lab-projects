import torch.nn as nn

class SlidingWindowLSTM(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        
        self.num_layers = cfg.model.num_layers
        self.input_size = cfg.model.input_size
        self.hidden_size = cfg.model.hidden_size
        self.num_classes = cfg.model.num_classes
        self.dropout_rate = cfg.model.dropout_rate

        self.lstm = nn.LSTM(
            input_size=self.input_size,
            hidden_size=self.hidden_size,
            num_layers=self.num_layers,
            batch_first=True,
            dropout=self.dropout_rate if self.num_layers > 1 else 0.0
        )

        self.dropout1 = nn.Dropout(self.dropout_rate)
        self.dropout2 = nn.Dropout(self.dropout_rate)

        self.classifier = nn.Linear(
            self.hidden_size,
            self.num_classes
        )

    def forward(self, x):
        """
        x: (batch_size, seq_len, input_size)
        """
        out = self.dropout1(x)
        out, (h_n, c_n) = self.lstm(out)

        # out: (batch_size, seq_len, hidden_size)
        # h_n: (num_layers, batch_size, hidden_size)

        out = out[:, -1, :]
        out = self.dropout2(out)
        logits = self.classifier(out)

        return logits
