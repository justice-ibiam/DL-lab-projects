from .idrid.dataset import IDRID
from torch.utils.data import DataLoader


def get_dataset(cfg, split='train'):
    if cfg.dataset.name == 'IDRID':
        dataset = IDRID(cfg, split)
    elif cfg.dataset.name == 'EyePACS':
        # TODO:
        raise NotImplementedError
    else:
        raise ValueError(f'Dataset "{cfg.dataset.name}" unknown')

    # TODO:
    #dataloader = ...
    dataloader = DataLoader(dataset, batch_size=cfg.dataset.batch_size)

    return dataset, dataloader
