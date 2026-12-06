from itertools import chain

import torch
from huggingface_hub import CommitOperationAdd, HfApi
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
        self.hf_api = None
        if self.cfg_trainer.get("hf_push_to_hub", False):
            repo_id = self.cfg_trainer.get("hf_repo_id")
            if not repo_id:
                raise ValueError("Set trainer.hf_repo_id to upload checkpoints")
            self.hf_api = HfApi()
            repo = self.hf_api.create_repo(
                repo_id,
                private=self.cfg_trainer.get("hf_repo_is_private", True),
                repo_type="model",
                exist_ok=True,
            )
            self.hf_repo_id = repo.repo_id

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

    def _save_checkpoint(self, epoch, save_best=False, only_best=False):
        checkpoint = super()._save_checkpoint(
            epoch, save_best=save_best, only_best=only_best
        )
        if self.hf_api is not None:
            paths = ["checkpoint-last/checkpoint.pth"]
            if save_best:
                paths.append("checkpoint-best/checkpoint.pth")
            self.hf_api.create_commit(
                repo_id=self.hf_repo_id,
                repo_type="model",
                commit_message=f"Update checkpoint after epoch {epoch}",
                operations=[
                    CommitOperationAdd(path_in_repo=path, path_or_fileobj=checkpoint)
                    for path in paths
                ],
            )
            self.logger.info(f"Updated {self.hf_repo_id}: {', '.join(paths)}")
        return checkpoint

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
