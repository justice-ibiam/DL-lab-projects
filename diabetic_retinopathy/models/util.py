from .own_cnn.model import OwnCNN
from .basic_cnn.model import BasicCNN
from .resnet50.utils import get_resnet50_model
from diabetic_retinopathy.models.coral_head.model import CoralHead


def get_model(cfg):
    if cfg.model.name == 'BasicCNN':
        model = BasicCNN(cfg.model)
    elif cfg.model.name=='OwnCNN':
        model = OwnCNN(cfg.model)
    elif cfg.model.name == 'resnet50':
        model = get_resnet50_model(cfg.model.num_outputs, cfg.model.pretrained)
        if getattr(cfg.model, 'type', 'linear') == 'ordinal':
            from diabetic_retinopathy.models.coral_head import CoralHead
            model = get_resnet50_model(cfg.model.num_outputs, cfg.model.pretrained)
    else: 
        raise ValueError(f'Model "{cfg.model.name}" unknown')

    return model
    
