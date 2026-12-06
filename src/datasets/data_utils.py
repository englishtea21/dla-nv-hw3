from itertools import repeat

from hydra.utils import instantiate

from src.datasets.collate import collate_fn
from src.utils.init_utils import set_worker_seed


def inf_loop(dataloader):
    """
    Wrapper function for endless dataloader.
    Used for iteration-based training scheme.

    Args:
        dataloader (DataLoader): classic finite dataloader.
    """
    for loader in repeat(dataloader):
        yield from loader


def move_batch_transforms_to_device(batch_transforms, device):
    """
    Move batch_transforms to device.

    Notice that batch transforms are applied on the batch
    that may be on GPU. Therefore, it is required to put
    batch transforms on the device. We do it here.

    Batch transforms are required to be an instance of nn.Module.
    If several transforms are applied sequentially, use nn.Sequential
    in the config (not torchvision.Compose).

    Args:
        batch_transforms (dict[Callable] | None): transforms that
            should be applied on the whole batch. Depend on the
            tensor name.
        device (str): device to use for batch transforms.
    """
    for transform_type in batch_transforms.keys():
        transforms = batch_transforms.get(transform_type)
        if transforms is not None:
            for transform_name in transforms.keys():
                transforms[transform_name] = transforms[transform_name].to(device)


def get_dataloaders(config, text_encoder=None, device="cpu", val_batch_size=None):
    """
    Create dataloaders for each of the dataset partitions.
    Also creates instance and batch transforms.

    Args:
        config (DictConfig): hydra experiment config.
        text_encoder (CTCTextEncoder | None): optional encoder for text datasets.
        device (str): device to use for batch transforms.
        val_batch_size (int | None): override batch size for evaluation partitions.
    Returns:
        dataloaders (dict[DataLoader]): dict containing dataloader for a
            partition defined by key.
        batch_transforms (dict[Callable] | None): transforms that
            should be applied on the whole batch. Depend on the
            tensor name.
    """
    # transforms or augmentations init
    batch_transforms = instantiate(config.transforms.batch_transforms)
    move_batch_transforms_to_device(batch_transforms, device)

    # dataloaders init
    dataset_kwargs = {"text_encoder": text_encoder} if text_encoder is not None else {}
    collate_kwargs = (
        {} if "collate_fn" in config.dataloader else {"collate_fn": collate_fn}
    )
    dataloaders = {}
    for dataset_partition in config.datasets.keys():
        dataset = instantiate(config.datasets[dataset_partition], **dataset_kwargs)
        is_train = dataset_partition == "train"
        batch_size = config.dataloader.batch_size
        if not is_train and val_batch_size is not None:
            batch_size = val_batch_size

        if is_train and batch_size > len(dataset):
            raise ValueError(
                f"Training batch size {batch_size} exceeds dataset size {len(dataset)}"
            )

        partition_dataloader = instantiate(
            config.dataloader,
            dataset=dataset,
            batch_size=batch_size,
            drop_last=is_train,
            shuffle=is_train,
            worker_init_fn=set_worker_seed,
            **collate_kwargs,
        )
        dataloaders[dataset_partition] = partition_dataloader

    return dataloaders, batch_transforms
