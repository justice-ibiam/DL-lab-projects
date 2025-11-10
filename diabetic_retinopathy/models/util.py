from .own_cnn.model import OwnCNN
from .basic_cnn.model import BasicCNN
from .resnet50.utils import get_resnet50_model
from .densenet121.utils import get_densenet121_model
from .efficient_net_b0.utils import get_efficientnet_b0


def get_model(cfg, model_name):
    if cfg.model.name == 'BasicCNN':
        model = BasicCNN(cfg.model)
    elif cfg.model.name=='OwnCNN':
        model = OwnCNN(cfg.model)
    elif model_name == 'resnet50':
        model = get_resnet50_model(cfg.model.num_outputs, cfg.model.pretrained)
    elif model_name == "densenet121":
        model = get_densenet121_model(cfg.model.num_outputs, cfg.model.pretrained)
    elif model_name == "efficientnet_b0":
        model = get_efficientnet_b0(cfg.model.num_outputs, cfg.model.pretrained)
    else: 
        raise ValueError(f'Model "{cfg.model.name}" unknown')

    return model
    
