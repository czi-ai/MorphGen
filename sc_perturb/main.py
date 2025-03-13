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
import os
import glob

# from pytorch_lightning.profilers import PyTorchProfiler


def include_fn(path):
    # Exclude directories like "wandb_logs" or "hydra_outputs"
    for excluded in ["wandb_logs", "outputs"]:
        if excluded in path:
            return False
    # Include only .py and .yaml files
    return path.endswith(".py") or path.endswith(".yaml")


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


def get_best_checkpoint(ckpt_dir: str):
    """
    Searches for checkpoint files in `ckpt_dir` and returns the path
    corresponding to the lowest validation loss based on the filename format.
    It supports filenames such as "epoch=00-val_loss=0.02.ckpt" or "05-0.23.ckpt".
    """
    ckpts = glob.glob(os.path.join(ckpt_dir, "*.ckpt"))
    if not ckpts:
        return None

    best_ckpt = None
    best_loss = float("inf")
    for ckpt in ckpts:
        base = os.path.basename(ckpt)
        try:
            parts = base.split("-")
            if len(parts) < 2:
                continue
            loss_str = parts[1].replace(".ckpt", "")
            # If the loss_str contains "=", extract the part after "=".
            if "=" in loss_str:
                loss_str = loss_str.split("=")[1]
            val_loss = float(loss_str)
        except Exception as e:
            print(f"Error parsing checkpoint {ckpt}: {e}")
            continue

        if val_loss < best_loss:
            best_loss = val_loss
            best_ckpt = ckpt
    return best_ckpt


def get_last_checkpoint(ckpt_dir: str):
    """
    Searches for checkpoint files matching the "last*.ckpt" pattern in `ckpt_dir`
    and returns the most recently modified one.
    """
    ckpts = glob.glob(os.path.join(ckpt_dir, "last*.ckpt"))
    if not ckpts:
        return None
    # Sort files by modification time (most recent first)
    ckpts.sort(key=os.path.getmtime, reverse=True)
    return ckpts[0]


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

    # WandB Logger
    logger = WandbLogger(
        project=config.wandb.project,
        name=config.wandb.run_name,
        save_dir=config.wandb.save_dir,
        mode=config.wandb.mode,
    )
    # Log the relevant files
    logger.experiment.log_code(root=".", include_fn=include_fn)
    # Callbacks
    lr_monitor = LearningRateMonitor(logging_interval="step")
    # Build a checkpoint folder name using key hyperparameters.
    ckpt_dir = os.path.join(
        "./checkpoints",
        f"{args.model.encoder_type}_maxlr_{args.model.max_lr}_minlr_{args.model.min_lr}_reduce_chnnls_{args.model.reduce_channels}_temperature_{args.model.temperature}_moco_{args.model.moco}_contrastive_warmup_{args.model.cross_entropy_warmup}",
    )
    os.makedirs(ckpt_dir, exist_ok=True)

    checkpoint_callback = ModelCheckpoint(
        dirpath=ckpt_dir,  # save checkpoints in our folder
        monitor="val_loss",  # monitor validation loss
        mode="min",  # lower is better
        filename="{epoch:02d}-{val_loss:.2f}",
        save_top_k=1,  # keep only the best checkpoint
        save_last=True,
    )

    # If continue_checkpoint flag is True, continue from the last checkpoint.
    ckpt_path = None
    if args.continue_checkpoint:
        # last_ckpt = os.path.join(ckpt_dir, "last.ckpt")
        ckpt_path = get_last_checkpoint(ckpt_dir)  # last_ckpt
        if ckpt_path:
            print(f"Resuming training from last checkpoint: {ckpt_path}")
        else:
            print(
                "continue_checkpoint is True but no last checkpoint was found; starting fresh."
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
        # strategy="ddp_find_unused_parameters_true",
        # use_distributed_sampler=False,
        accumulate_grad_batches=grad_accum_steps,
        logger=logger,
        callbacks=[lr_monitor, checkpoint_callback],
        log_every_n_steps=5,  # Log every step
        # overfit_batches=16,
        # profiler=pytorch_profiler,
    )
    # lr_finder(model, train_loader, val_loader, trainer)

    # Train the model
    trainer.fit(model, train_loader, val_loader, ckpt_path=ckpt_path)
    # trainer.fit(model, train_loader)

    # Test the model
    trainer.test(model, test_loader)


if __name__ == "__main__":
    main()
