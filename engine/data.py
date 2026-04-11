import torch

from dataset import MyData, custom_collate_fn
from configs.config import config


def prepare_dataloader(dataset: torch.utils.data.Dataset, batch_size: int, is_train=True):
    generator = torch.Generator()
    generator.manual_seed(config.rand_seed)
    return torch.utils.data.DataLoader(
        dataset=dataset, batch_size=batch_size, num_workers=min(config.num_workers, batch_size), pin_memory=True,
        shuffle=is_train, drop_last=True, collate_fn=custom_collate_fn if is_train and config.dynamic_size else None,
        prefetch_factor=2, persistent_workers=False,
        generator=generator if is_train else None,
    )


def init_data_loaders(accelerator):
    train_loader = prepare_dataloader(
        MyData(datasets=config.training_set, data_size=None if config.dynamic_size else config.size, is_train=True),
        config.batch_size, is_train=True
    )
    accelerator.print(len(train_loader), f"batches of train dataloader {config.training_set} have been created.")
    return train_loader
