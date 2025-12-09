import torch
import torch.nn as nn
import torch.nn.functional as F
from ..basic_cnn.model import BasicCNN

class FiveClassCNN(nn.Module):
    def __init__(self, cfg, ckpt_path):
        super().__init__()
        self.depth = cfg.depth
        self.num_classes = cfg.num_classes

        # 1) Base model mit *alter* Architektur erstellen
        base_model = BasicCNN(cfg)  # oder get_model(cfg), wenn das BasicCNN zurückgibt

        # 2) Checkpoint laden
        checkpoint = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        old_state = checkpoint["model_state"]  # ggf. Key anpassen

        # 3) state_dict filtern: alles außer lin_3 laden
        new_state = base_model.state_dict()
        filtered_state = {}

        for k, v in old_state.items():
            # letzte Layer im alten Modell heißt "lin_3.*" → überspringen
            if k.startswith("lin_3."):
                continue
            # nur übernehmen, wenn Key existiert und Shape passt
            if k in new_state and new_state[k].shape == v.shape:
                filtered_state[k] = v

        # 4) Gefilterte Gewichte laden (lin_3 bleibt uninitialisiert)
        base_model.load_state_dict(filtered_state, strict=False)

        # 5) Kopf (lin_3) neu definieren, mit neuer Klassenanzahl
        in_features = base_model.lin_3.in_features  # = 8
        base_model.lin_3 = nn.Linear(in_features, self.num_classes)

        # 6) Base Model speichern
        self.model = base_model

         #make sure to only train last layer
 #       for param in self.model.parameters():
  #           param.requires_grad = False
   #     for param in self.model.lin_3.parameters():
    #        param.requires_grad = True

    def forward(self, x):
        return self.model(x)