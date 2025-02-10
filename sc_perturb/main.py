import hydra
import pytorch_lightning as pl
import torch
import torch.profiler
from data.datamodule import CellDataModule
from omegaconf import DictConfig
from pl_modules.pl_module import MoleculeClassifier, PerturbationContrastiveModule
from pytorch_lightning import seed_everything
from pytorch_lightning.callbacks import LearningRateMonitor, ModelCheckpoint
from pytorch_lightning.loggers import WandbLogger
# from pytorch_lightning.profilers import PyTorchProfiler

def create_model(args, img_size, num_classes):
    if args.train_contrastive:
        config = args.cont_model
        model_cls = PerturbationContrastiveModule
    else:
        config = args.clf_model
        model_cls = MoleculeClassifier

    # Common configuration setup
    config.img_size = tuple(img_size)
    config.num_classes = num_classes

    return config, model_cls(config)

@hydra.main(config_path="./cfgs/", config_name="rxrx1.yaml", version_base="1.2")
def main(config: DictConfig):
    args = config

    seed_everything(args.seed)
    torch.set_float32_matmul_precision("high")
    # print(args)
    data_module = CellDataModule(args)

    train_loader = data_module.get_train_loader()
    val_loader = data_module.get_val_loader()
    test_loader = data_module.get_test_loader()

    # Model instantiation
    num_classes = len(data_module.metadata["sirna_id"].unique())
    img_size = train_loader.dataset[0][0].shape

    args.model, model = create_model(args, img_size, num_classes)

    # Gradient accumulation steps
    # grad_accum_steps = args.effective_batch_size // (args.batch_size * 1)  # single gpu
    grad_accum_steps = args.effective_batch_size // (
        args.batch_size * torch.cuda.device_count()
    )  # ddp
    print("Gradient accumulation steps:", grad_accum_steps)
    grad_accum_steps = 1

    # WandB Logger
    logger = WandbLogger(
        project=config.wandb.project,
        name=config.wandb.run_name,
        save_dir=config.wandb.save_dir,
        mode=config.wandb.mode,
    )

    # Callbacks
    lr_monitor = LearningRateMonitor(logging_interval="step")

    # Define the checkpoint callback to monitor validation loss
    checkpoint_callback = ModelCheckpoint(
        monitor="val_loss",  # Metric to monitor
        mode="min",  # Save the model with the minimum validation loss
        filename="{epoch:02d}-{val_loss:.2f}",  # Naming convention for saved checkpoints
        save_top_k=1,  # Save only the best model
    )

    # Define the PyTorch Profiler
    # pytorch_profiler = PyTorchProfiler(
    #     on_trace_ready=torch.profiler.tensorboard_trace_handler("./profiler_logs"),
    #     record_shapes=True,  # Record shapes of the tensors
    #     with_stack=True,  # Include stack trace
    #     schedule=torch.profiler.schedule(
    #         wait=1,  # Warm-up steps
    #         warmup=1,  # Warm-up steps
    #         active=3,  # Steps to profile
    #         repeat=2,  # Repeat the profiling steps
    #     ),
    # )
    # Trainer
    trainer = pl.Trainer(
        max_epochs=args.model.num_epochs,
        accelerator="gpu",
        devices=1,
        # devices=torch.cuda.device_count(),
        # strategy="ddp",
        # use_distributed_sampler=False,
        accumulate_grad_batches=grad_accum_steps,
        logger=logger,
        callbacks=[lr_monitor, checkpoint_callback],
        log_every_n_steps=5,  # Log every step
        overfit_batches=16,
        # profiler=pytorch_profiler,
    )
    # lr_finder(model, train_loader, val_loader, trainer)

    # Train the model
    trainer.fit(model, train_loader, val_loader)
    # trainer.fit(model, train_loader)

    # Test the model
    trainer.test(model, test_loader)


if __name__ == "__main__":
    main()
