from .own_cnn.model import OwnCNN
from .basic_cnn.model import BasicCNN
from .resnet50.utils import get_resnet50_model
from .efficient_net_b0.utils import get_efficientnet_b0_model
from .densenet121.utils import get_densenet121_model
import torch.nn as nn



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

def set_trainable_layers(model: nn.Module, mode: str = "fc", model_name="resnet50"):
    """
    Set which parts of ResNet50, EfficientNet-B0, and DenseNet121 are trainable.
    
    mode: "fc", "classifier", "last_block", "all"
    model_name: "resnet50", "efficientnet_b0", "densenet121"
    """

    assert mode in ["fc", "classifier", "last_block", "all"], f"Unknown mode: {mode}"

    # Freeze everything first
    for param in model.parameters():
        param.requires_grad = False

    # -----------------------------
    # FC / Classifier only
    if mode in ["fc", "classifier"]:
        if model_name == "resnet50":
            for p in model.fc.parameters():
                p.requires_grad = True
        elif model_name == "densenet121":
            for p in model.classifier.parameters():
                p.requires_grad = True
        elif model_name == "efficientnet_b0":
            # EfficientNet classifier is Sequential: [Dropout, Linear]
            for p in model.classifier.parameters():
                p.requires_grad = True

        print("Training classifier only.")
        return

    # Last block + classifier
    if mode == "last_block":
        if model_name == "resnet50":
            for p in model.layer4.parameters():
                p.requires_grad = True
            for p in model.fc.parameters():
                p.requires_grad = True

        elif model_name == "densenet121":
            # DenseNet last dense block is denseblock4
            for p in model.features.denseblock4.parameters():
                p.requires_grad = True
            for p in model.classifier.parameters():
                p.requires_grad = True

        elif model_name == "efficientnet_b0":
            # Last EfficientNet block is at index -2 inside model.features
            last_block = model.features[-2]  
            for p in last_block.parameters():
                p.requires_grad = True
            for p in model.classifier.parameters():
                p.requires_grad = True

        print("Training last block + classifier.")
        return


    # Full Finetuning
    if mode == "all":
        for param in model.parameters():
            param.requires_grad = True
        print("Training ALL layers.")
