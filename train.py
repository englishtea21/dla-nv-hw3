import warnings

import hydra
import torch
from hydra.utils import instantiate
from omegaconf import OmegaConf

from src.datasets.data_utils import get_dataloaders
from src.utils.init_utils import set_random_seed, setup_saving_and_logging

warnings.filterwarnings("ignore", category=UserWarning)


@hydra.main(version_base=None, config_path="src/configs", config_name="hifi_gan")
def main(config):
    """
    Main script for training. Instantiates the model, optimizer, scheduler,
    metrics, logger, writer, and dataloaders. Runs Trainer to train and
    evaluate the model.

    Args:
        config (DictConfig): hydra experiment config.
    """
    set_random_seed(config.trainer.seed)

    logger = setup_saving_and_logging(config)
    writer = instantiate(
        config.writer, logger, OmegaConf.to_container(config, resolve=True)
    )

    if config.trainer.device == "auto":
        device = (
            "cuda"
            if torch.cuda.is_available()
            else ("mps" if torch.mps.is_available() else "cpu")
        )
    else:
        device = config.trainer.device

    dataloaders, batch_transforms = get_dataloaders(
        config,
        device=device,
        val_batch_size=config.get("data", {}).get("val_batch_size"),
    )

    model = instantiate(config.model)
    if not isinstance(model, torch.nn.Module):
        model = torch.nn.ModuleDict(dict(model))
    model.to(device)
    if config.trainer.get("compile", False):
        modules = model.values() if isinstance(model, torch.nn.ModuleDict) else (model,)
        for module in modules:
            module.compile()
    logger.info(model)
    n_parameters = sum(parameter.numel() for parameter in model.parameters())
    logger.info("Total parameters: %s", f"{n_parameters:,}")

    metrics = {
        part: [
            instantiate(metric) for metric in config.get("metrics", {}).get(part, [])
        ]
        for part in ("train", "inference")
    }

    trainer_factory = instantiate(config.trainer.factory)
    trainer = trainer_factory(
        model=model,
        criterion=instantiate(config.loss_function).to(device),
        metrics=metrics,
        config=config,
        device=device,
        dataloaders=dataloaders,
        epoch_len=config.trainer.get("epoch_len"),
        logger=logger,
        writer=writer,
        batch_transforms=batch_transforms,
        skip_oom=config.trainer.get("skip_oom", True),
    )

    trainer.train()


if __name__ == "__main__":
    main()
