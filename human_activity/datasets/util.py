from .hapt import HAPT
from torch.utils.data import DataLoader



def get_dataset(cfg, split='train'):
    if cfg.dataset.name == "hapt":
        dataset, dataloader = get_hapt_dataset(cfg, split = split)
        return dataset, dataloader
    else:
        assert "Dataset name missing or incorrect"

def get_hapt_dataset(cfg, split='train'):
    dataset = HAPT(cfg, split)
    dataloader = DataLoader(dataset,batch_size=cfg.dataset.batch_size)

    return dataset, dataloader

