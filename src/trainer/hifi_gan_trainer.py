from itertools import chain

import torch
from hydra.utils import instantiate

from src.logger.utils import plot_mel_comparison
from src.trainer.base_trainer import BaseTrainer


class HiFiGANTrainer(BaseTrainer):
    @classmethod
    def from_config(cls, config, model, **trainer_kwargs):
        parameters = {
            "generator": model["generator"].parameters(),
            "discriminator": chain(
                model["mpd"].parameters(), model["msd"].parameters()
            ),
        }
        optimizers = {
            name: instantiate(
                config.optimizer[name],
                params=filter(lambda parameter: parameter.requires_grad, group),
                _convert_="all",
            )
            for name, group in parameters.items()
        }
        lr_schedulers = {
            name: instantiate(config.lr_scheduler[name], optimizer=optimizer)
            for name, optimizer in optimizers.items()
        }
        return cls(
            config=config,
            model=model,
            optimizers=optimizers,
            lr_schedulers=lr_schedulers,
            **trainer_kwargs,
        )

    def __init__(self, optimizers, lr_schedulers, *, text_encoder=None, **kwargs):
        self.optimizers = optimizers
        self.lr_schedulers = lr_schedulers
        super().__init__(
            optimizer=optimizers["generator"],
            lr_scheduler=lr_schedulers["generator"],
            text_encoder=text_encoder,
            **kwargs,
        )

    def train(self):
        # A step interrupted between the D and G updates is not resumable.
        self._train_process()

    def process_batch(self, batch, metrics):
        batch = self.transform_batch(self.move_batch_to_device(batch))
        real = batch["waveform"]

        optim_d = self.optimizers["discriminator"]
        optim_g = self.optimizers["generator"]
        if self.is_train:
            optim_g.zero_grad(set_to_none=True)
            optim_d.zero_grad(set_to_none=True)

        generated = self.model["generator"](batch["mel"])
        mpd, msd = self._discriminate(real, generated.detach())
        batch.update(self.criterion.discriminator(mpd[:2], msd[:2]))
        if self.is_train:
            batch["loss_d"].backward()
            self._clip_grad_norm(self._discriminator_parameters())
            optim_d.step()
            del mpd, msd

            # Keep gradients through the fake waveform while freezing discriminator weights.
            trainable = [p for p in self._discriminator_parameters() if p.requires_grad]
            for parameter in trainable:
                parameter.requires_grad_(False)
            try:
                mpd, msd = self._discriminate(real, generated)
                batch.update(self._generator_losses(real, generated, mpd, msd))
                batch["loss_g"].backward()
            finally:
                for parameter in trainable:
                    parameter.requires_grad_(True)
            self._clip_grad_norm(self.model["generator"].parameters())
            optim_g.step()
        else:
            batch.update(self._generator_losses(real, generated, mpd, msd))

        batch["loss"] = batch["loss_g"]
        batch["generated_waveform"] = generated.detach()
        for name in self.config.writer.loss_names:
            metrics.update(name, batch[name].item())
        for metric in self.metrics["train" if self.is_train else "inference"]:
            metrics.update(metric.name, metric(**batch))
        return batch

    def _generator_losses(self, real, generated, mpd, msd):
        scores, real_features, generated_features = (
            period + scale for period, scale in zip(mpd[1:], msd[1:], strict=True)
        )
        return self.criterion(
            scores, real_features, generated_features, real, generated
        )

    def _discriminator_parameters(self):
        return chain(self.model["mpd"].parameters(), self.model["msd"].parameters())

    def _discriminate(self, real, generated):
        return self.model["mpd"](real, generated), self.model["msd"](real, generated)

    def _train_epoch(self, epoch):
        logs = super()._train_epoch(epoch)
        for scheduler in self.lr_schedulers.values():
            if scheduler is not None:
                scheduler.step()
        return logs

    @torch.no_grad()
    def _log_batch(self, batch_idx, batch, mode="train"):
        if mode == "train":
            self.writer.add_scalars(
                {
                    f"lr_{name}": optimizer.param_groups[0]["lr"]
                    for name, optimizer in self.optimizers.items()
                }
            )
        length = int(batch["waveform_lengths"][0])
        sample_rate = self.config.mel.sample_rate
        hop_length = self.config.mel.hop_length
        real = batch["waveform"][0]
        generated = batch["generated_waveform"][0]
        self.writer.add_audio("waveform", real[..., :length], sample_rate=sample_rate)
        self.writer.add_audio(
            "generated_waveform", generated[..., :length], sample_rate=sample_rate
        )

        mels = self.criterion.mel_loss.mel_transform(torch.cat((real, generated)))
        frames = (length + hop_length - 1) // hop_length
        self.writer.add_image(
            "mel_spectrograms",
            plot_mel_comparison(mels[..., :frames], hop_length, sample_rate),
        )

    def _optimizer_state(self):
        return {
            "optimizer": {
                name: optimizer.state_dict()
                for name, optimizer in self.optimizers.items()
            },
            "lr_scheduler": {
                name: scheduler.state_dict() if scheduler is not None else None
                for name, scheduler in self.lr_schedulers.items()
            },
        }

    def _restore_optimizer_state(self, checkpoint):
        for name, optimizer in self.optimizers.items():
            optimizer.load_state_dict(checkpoint["optimizer"][name])
            scheduler = self.lr_schedulers[name]
            scheduler_state = checkpoint["lr_scheduler"][name]
            if scheduler is not None and scheduler_state is not None:
                scheduler.load_state_dict(scheduler_state)
