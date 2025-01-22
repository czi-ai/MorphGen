import time

import pytorch_lightning as pl
from torch.utils.data import DataLoader, Dataset
from data.datamodule import CellDataModule
from sklearn.model_selection import train_test_split
import torch
import torch.nn as nn
import pandas as pd
import torch.optim as optim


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
