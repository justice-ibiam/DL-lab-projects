from .own_cnn.model import OwnCNN
from .basic_cnn.model import BasicCNN
from .transfer_model.model import TransferModel


def get_model(cfg):
    if cfg.model.name == 'BasicCNN':
        model = BasicCNN(cfg.model)
    else:
        if cfg.model.name == 'TransferModel':
            model = TransferModel(cfg.model)
        else: 
            raise ValueError(f'Model "{cfg.model.name}" unknown')

    return model
    
