import torch

from dataset import MyData, custom_collate_fn
from configs.config import config


def prepare_dataloader(dataset: torch.utils.data.Dataset, batch_size: int, is_train=True):
    # Prepare dataloaders
    return torch.utils.data.DataLoader(
        dataset=dataset, batch_size=batch_size, num_workers=min(config.num_workers, batch_size), pin_memory=True,
        shuffle=is_train, sampler=None, drop_last=True, collate_fn=custom_collate_fn if is_train and config.dynamic_size else None,
        prefetch_factor=2, persistent_workers=False,
    )


def init_data_loaders(accelerator):
    # Prepare datasets
    train_loader = prepare_dataloader(
        MyData(datasets=config.training_set, data_size=None if config.dynamic_size else config.size, is_train=True),
        config.batch_size, is_train=True
    )
    accelerator.print(len(train_loader), "batches of train dataloader {} have been created.".format(config.training_set))
    return train_loader
