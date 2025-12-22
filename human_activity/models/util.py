from models.lstm.lstm_cell import SlidingWindowLSTM


def get_model(cfg):
    print(cfg.model.name)
    if cfg.model.name == 'lstm_cell':
        model = SlidingWindowLSTM(cfg)
        print(model)
        return model
    

# def get_lstm_model(cfg):
#     model = SlidingWindowLSTM(cfg)
#     return model