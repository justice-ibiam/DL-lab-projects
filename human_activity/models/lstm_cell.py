import torch.nn as nn

class SlidingWindowLSTM(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        
        self.num_layers = cfg.num_layers
        self.input_size = cfg.input_size
        self.hidden_size = cfg.hidden_size

        self.lstm = nn.LSTM(
            input_size=self.input_size,
            hidden_size=self.hidden_size,
            num_layers=self.num_layers,
            batch_first=True
        )

    def forward(self, x):
        """
        x: (batch_size, seq_len, input_size)
        """
        out, (h_n, c_n) = self.lstm(x)

        # out: (batch_size, seq_len, hidden_size)
        # h_n: (num_layers, batch_size, hidden_size)

        return out
