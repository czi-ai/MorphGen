import time

import pytorch_lightning as pl
from torch.utils.data import DataLoader, Dataset


def test_num_workers(dataset: Dataset, batch_size: int, workers: int):
    loader = DataLoader(dataset, batch_size=batch_size, num_workers=workers)
    print(
        "Testing DataLoader with num_workers =", workers, " nof batches:", len(loader)
    )

    start_time = time.time()
    for i, batch in enumerate(loader):
        print(f"Batch {i}: {batch[0].shape}")
    elapsed_time = time.time() - start_time
    print(f"num_workers={workers}: {elapsed_time:.2f}s")


def dataset_iteration(dataset: Dataset):
    start_time = time.time()
    for i in range(len(dataset)):
        if i % 256 == 0:
            print(f"Dataset iteration: {i}/{len(dataset)}")
        dataset[i]
    elapsed_time = time.time() - start_time
    print(f"Dataset iteration: {elapsed_time:.2f}s")


def lr_finder(
    model: pl.LightningModule,
    train_loader: DataLoader,
    val_loader: DataLoader,
    trainer: pl.Trainer,
):
    tuner = pl.tuner.Tuner(trainer)
    lr_finder = tuner.lr_find(
        model=model, train_dataloaders=train_loader, val_dataloaders=val_loader
    )
    new_lr = lr_finder.suggestion()
    print(f"New learning rate: {new_lr}")
    model.hparams.lr = new_lr
    # Reset optimizer by manually calling `configure_optimizers`
    optimizers = model.configure_optimizers()
    trainer.optimizers = optimizers if isinstance(optimizers, list) else [optimizers]
