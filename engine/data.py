import torch

from dataset import MyData
from configs.config import config


def prepare_dataloader(dataset: torch.utils.data.Dataset, batch_size: int, is_train=True):
    return torch.utils.data.DataLoader(
        dataset=dataset, batch_size=batch_size, num_workers=min(config.num_workers, batch_size), pin_memory=True,
        shuffle=is_train, drop_last=True,
        prefetch_factor=2, persistent_workers=False,
    )


def init_data_loaders(accelerator):
    if config.dynamic_size is not None:
        from engine.dynamic_sampler import prepare_dynamic_dataloader
        train_loader = prepare_dynamic_dataloader(
            MyData(datasets=config.training_set, data_size=None, is_train=True, list_file=config.train_list),
            config.batch_size, accelerator.num_processes
        )
    else:
        train_loader = prepare_dataloader(
            MyData(datasets=config.training_set, data_size=config.max_size, is_train=True, list_file=config.train_list),
            config.batch_size, is_train=True
        )
    accelerator.print(len(train_loader), f"batches of train dataloader {config.train_list or config.training_set} have been created.")
    return train_loader
