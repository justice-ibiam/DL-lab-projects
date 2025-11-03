from diabetic_retinopathy.models.own_cnn.model import OwnCNN
from .basic_cnn.model import BasicCNN


def get_model(cfg):
    if cfg.model.name == 'BasicCNN':
        model = BasicCNN(cfg.model)
    else:
        if cfg.model.name == 'OwnCNN':
            model = OwnCNN(cfg.model)
        else: 
            raise ValueError(f'Model "{cfg.model.name}" unknown')

    return model
    
