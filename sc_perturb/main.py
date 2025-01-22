import os

import hydra
import pandas as pd
import pytorch_lightning as pl
import torch
import torch.nn as nn
import torch.optim as optim
import torch.profiler
from data.datamodule import CellDataModule
from omegaconf import DictConfig
from pl_modules.pl_module import MoleculeClassifier
from pytorch_lightning import seed_everything
from pytorch_lightning.callbacks import LearningRateMonitor, ModelCheckpoint
from pytorch_lightning.loggers import WandbLogger
from pytorch_lightning.profilers import PyTorchProfiler
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader


def process_embeddings(args):
    import numpy as np

    image_embed_file = os.path.join(args.data_dir, "embeddings.csv")
    embeds = pd.read_csv(image_embed_file)
    data_module = CellDataModule(args)

    embeds = embeds.merge(
        data_module.metadata[["site_id", "sirna_id"]], on="site_id", how="left"
    )
    embeds = embeds.merge(
        data_module.metadata[["site_id", "cell_type"]], on="site_id", how="left"
    )

    feature_columns = [col for col in embeds.columns if col.startswith("feature_")]
    features = embeds[feature_columns].values

    # encode cell_labels
    from sklearn.preprocessing import LabelEncoder

    # labels = embeds["cell_type"].values # cell classification
    labels = embeds["sirna_id"].values  # perturbation classification

    label_encoder = LabelEncoder()
    labels = label_encoder.fit_transform(labels)

    num_classes = len(np.unique(labels))

    test_size = 0.2
    batch_size = 64
    lr = 1e-3
    num_epochs = 10

    from torch.utils.data import TensorDataset

    # Train-test split
    X_train, X_test, y_train, y_test = train_test_split(
        features, labels, test_size=test_size, stratify=labels, random_state=42
    )

    # Convert to PyTorch tensors
    X_train_tensor = torch.tensor(X_train, dtype=torch.float32)
    y_train_tensor = torch.tensor(y_train, dtype=torch.long)
    X_test_tensor = torch.tensor(X_test, dtype=torch.float32)
    y_test_tensor = torch.tensor(y_test, dtype=torch.long)

    # Create DataLoader
    train_dataset = TensorDataset(X_train_tensor, y_train_tensor)
    test_dataset = TensorDataset(X_test_tensor, y_test_tensor)
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

    # Define the model
    model = nn.Sequential(
        nn.Linear(X_train.shape[1], 512), nn.ReLU(), nn.Linear(512, num_classes)
    )
    # model = nn.Linear(X_train.shape[1], num_classes)
    model = model.to("cuda")

    # Define loss and optimizer
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=lr)
    # Training loop
    for epoch in range(num_epochs):
        model.train()
        total_loss = 0
        total_correct = 0
        total_size = 0
        for X_batch, y_batch in train_loader:
            X_batch, y_batch = X_batch.to("cuda"), y_batch.to("cuda")
            optimizer.zero_grad()
            outputs = model(X_batch)
            loss = criterion(outputs, y_batch)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
            total_size += y_batch.size(0)
            total_correct += (outputs.argmax(dim=1) == y_batch).sum().item()

        print(
            f"Epoch {epoch+1}/{num_epochs}, Loss: {total_loss/len(train_loader):.4f}, Accuracy: {total_correct/total_size:.4f}"
        )

        # Evaluation
        model.eval()
        correct = 0
        total = 0
        with torch.no_grad():
            for X_batch, y_batch in test_loader:
                X_batch, y_batch = X_batch.to("cuda"), y_batch.to("cuda")
                outputs = model(X_batch)
                _, predicted = torch.max(outputs, 1)
                total += y_batch.size(0)
                correct += (predicted == y_batch).sum().item()

        accuracy = correct / total
        print(f"Test Accuracy: {accuracy:.4f}")


@hydra.main(config_path="./cfgs/", config_name="rxrx1.yaml", version_base="1.2")
def main(config: DictConfig):
    args = config

    # process_embeddings(args)
    # exit()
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
    args.model.img_size = tuple(img_size)
    args.model.num_classes = num_classes
    model = MoleculeClassifier(args.model)

    # Gradient accumulation steps
    grad_accum_steps = args.effective_batch_size // (args.batch_size * 1)  # single gpu
    # grad_accum_steps = args.effective_batch_size // (
    #     args.batch_size * torch.cuda.device_count()
    # )  # ddp
    print("Gradient accumulation steps:", grad_accum_steps)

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
        accumulate_grad_batches=grad_accum_steps,
        logger=logger,
        callbacks=[lr_monitor, checkpoint_callback],
        log_every_n_steps=5,  # Log every step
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
