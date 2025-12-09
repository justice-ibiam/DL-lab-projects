from .own_cnn.model import OwnCNN
from .basic_cnn.model import BasicCNN
from .resnet50.utils import get_resnet50_model
from .bayesian_cnn.model import BayesianCNN


def get_model(cfg, ckpt_path=None):
    if cfg.model.name == 'BasicCNN':
        model = BasicCNN(cfg.model)
    elif cfg.model.name=='OwnCNN':
        model = OwnCNN(cfg.model)
    elif cfg.model.name == 'resnet50':
        model = get_resnet50_model(cfg.model.num_outputs, cfg.model.pretrained)
    elif cfg.model.name == 'BayesianCNN':
        model = BayesianCNN(cfg.model)
    else: 
        raise ValueError(f'Model "{cfg.model.name}" unknown')

    return model
    
