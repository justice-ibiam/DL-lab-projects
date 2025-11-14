from .own_cnn.model import OwnCNN
from .basic_cnn.model import BasicCNN
from .resnet50.utils import get_resnet50_model
from .efficient_net_b0.utils import get_efficientnet_b0_model
from .densenet121.utils import get_densenet121_model



def get_model(cfg):
    if cfg.model.name == 'BasicCNN':
        model = BasicCNN(cfg.model)
    elif cfg.model.name=='OwnCNN':
        model = OwnCNN(cfg.model)
    elif cfg.model.name == 'resnet50':
        model = get_resnet50_model(cfg)
    elif cfg.model.name=='densenet121':
        model = get_densenet121_model(cfg)
    elif cfg.model.name=='efficientnet_b0':
        model = get_efficientnet_b0_model(cfg)
    else: 
        raise ValueError(f'Model "{cfg.model.name}" unknown')

    return model
    
