from dataclasses import dataclass, field
from typing import Tuple

import numpy as np
import torch
from data.datamodule import CellDataModule
from modules.densenet import DenseNetwithClassifier
from pytorch_lightning import seed_everything
from torch import nn
from torch.optim.lr_scheduler import CosineAnnealingLR, LambdaLR
from torchvision.transforms.v2 import CutMix


@dataclass
class ModelParams:
    img_size: Tuple[int, int] = (512, 512)  # Image size for the model


@dataclass
class RxRx1Hyperparams:
    # data
    data_dir: str = "./../../data/rxrx1"
    save_numpy: bool = True
    batch_size: int = 32
    img_size: Tuple[int, int] = (512, 512)
    augment: bool = True
    normalize: bool = True
    num_workers: int = 0
    holdout_ratio: float = 0.0

    # model
    num_classes: int = 1139
    modify_first_layer: bool = True
    model: ModelParams = field(init=False)

    # training
    lr: float = 0.1024
    num_epochs: int = 100
    warmup_epochs: int = 5
    weight_decay: float = 1e-4
    momentum: float = 0.9
    effective_batch_size: int = 512

    # Random seed for reproducibility
    seed: int = 1337

    # Scheduler parameters
    t_max: int = field(
        init=False
    )  # Automatically set based on num_epochs and warmup_epochs

    def __post_init__(self):
        # Set T_max for CosineAnnealingLR
        self.t_max = self.num_epochs - self.warmup_epochs
        # set grad accum steps
        self.grad_accumulation_steps = self.effective_batch_size // self.batch_size
        # set model
        self.model = ModelParams(img_size=self.img_size)


def learning_rate_test(warmup_scheduler, cosine_scheduler, optimizer, num_epochs):
    lr_arr = []
    for e in range(num_epochs):
        lr_arr.append(optimizer.param_groups[0]["lr"])
        if e < 5:
            warmup_scheduler.step()
        else:
            cosine_scheduler.step()
    lr_arr.append(optimizer.param_groups[0]["lr"])
    # plot
    import matplotlib.pyplot as plt

    plt.plot(lr_arr)
    plt.savefig("lr.png")
    return lr_arr


def overfit_test(hparams, model, criterion, device):
    seed_everything(42)
    hparams.augment = False
    data_module = CellDataModule(hparams)
    train_loader = data_module.get_train_loader()
    model.to(device)
    optimizer = torch.optim.SGD(
        model.parameters(), lr=3e-4, momentum=0.9, weight_decay=1e-4
    )
    train_dataset = train_loader.dataset

    # create random subset of size 1000
    subset_indices = torch.randperm(len(train_dataset))[:1024]
    train_subset = torch.utils.data.Subset(train_dataset, subset_indices)

    # Create a new DataLoader for the subset
    train_loader = torch.utils.data.DataLoader(
        train_subset,
        batch_size=train_loader.batch_size,
        shuffle=True,  # Shuffle to ensure randomization within the subset
        num_workers=train_loader.num_workers,
        pin_memory=True,
    )
    # Training loop
    num_epochs = 15
    for e in range(num_epochs):
        model.train()
        total_loss = 0
        total_correct = 0
        total_size = 0

        # Train with gradient accumulation
        optimizer.zero_grad()
        for i, (X_batch, y_batch) in enumerate(train_loader):
            X_batch, y_batch = X_batch.to(device), y_batch.to(device)

            perturbation_output = model(X_batch)

            # Compute loss (using perturbation output for classification)
            loss = criterion(perturbation_output, y_batch)
            loss.backward()

            # Gradient accumulation
            optimizer.step()
            optimizer.zero_grad()

            # Metrics
            total_loss += loss.item() * y_batch.size(0)
            total_size += y_batch.size(0)
            total_correct += (perturbation_output.argmax(dim=1) == y_batch).sum().item()
        print(
            f"Epoch {e+1}/{num_epochs}, Loss: {total_loss/total_size:.4f}, "
            f"Accuracy: {total_correct/total_size:.4f}"
        )


def data_normalization_test(train_loader):
    for i, (X_batch, y_batch) in enumerate(train_loader):
        print(X_batch.shape, y_batch.shape)
        print("Check for channel-wise normalization")
        print(X_batch.mean(dim=(0, 2, 3)), X_batch.std(dim=(0, 2, 3)))
        if i == 10:
            break


def dataset_check(loader):
    dataset = loader.dataset
    for i in range(len(dataset)):
        dataset.use_numpy = True
        X_np, y_np = dataset[i]
        dataset.use_numpy = False
        X, y = dataset[i]
        # check they are the same
        assert torch.allclose(X, torch.tensor(X_np, dtype=torch.float32))
        assert torch.allclose(torch.tensor(y), torch.tensor(y_np, dtype=torch.long))
        if i == 10:
            break

    print("Dataset check passed!")


def main():
    hparams = RxRx1Hyperparams()
    seed_everything(hparams.seed)
    # Define the model with the number of classes for each task
    model = DenseNetwithClassifier(
        num_classes_perturbation=hparams.num_classes,
        modify_first_layer=hparams.modify_first_layer,
    )
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)

    data_module = CellDataModule(hparams)
    train_loader = data_module.get_train_loader()
    # val_loader = data_module.get_val_loader()
    test_loader = data_module.get_test_loader()

    # Define loss and optimizer
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.SGD(
        model.parameters(),
        lr=hparams.lr,
        momentum=hparams.momentum,
        weight_decay=hparams.weight_decay,
    )

    # Learning rate scheduler with warm-up
    def warmup_scheduler(epoch):
        warmup_epochs = hparams.warmup_epochs
        if epoch < warmup_epochs:
            return epoch / warmup_epochs  # Linear warmup
        return 1.0  # Constant factor during cosine annealing

    warmup = LambdaLR(optimizer, lr_lambda=warmup_scheduler)
    scheduler = CosineAnnealingLR(
        optimizer, T_max=hparams.t_max
    )  # 100 epochs total, subtract warmup period
    cutmix_transform = CutMix(num_classes=hparams.num_classes, alpha=1.0)

    # dataset_check(test_loader)
    # data_normalization_test(train_loader)
    # learning_rate_test(warmup, scheduler, optimizer, hparams.num_epochs)
    # overfit_test(hparams, model, criterion, device)
    # exit()

    # Training loop
    num_epochs = hparams.num_epochs
    grad_accumulation_steps = (
        hparams.grad_accumulation_steps
    )  # Effective batch size divided by batch size

    train_loss_arr = []
    train_acc_arr = []
    test_loss_arr = []
    test_acc_arr = []

    for e in range(num_epochs):
        model.train()
        total_loss = 0
        total_correct = 0
        total_size = 0

        # Train with gradient accumulation
        optimizer.zero_grad()
        for i, (X_batch, y_batch) in enumerate(train_loader):
            X_batch, y_batch = X_batch.to(device), y_batch.to(device)
            if np.random.rand() < 0.2:
                X_batch, y_batch = cutmix_transform(X_batch, y_batch)

            perturbation_output = model(X_batch)

            # Compute loss (using perturbation output for classification)
            loss = criterion(perturbation_output, y_batch) / grad_accumulation_steps
            loss.backward()

            # Gradient accumulation
            if (i + 1) % grad_accumulation_steps == 0 or (i + 1) == len(train_loader):
                optimizer.step()
                optimizer.zero_grad()

            # Metrics
            total_loss += loss.item() * grad_accumulation_steps
            total_size += y_batch.size(0)
            if y_batch.ndimension() == 2:
                total_correct += (
                    (perturbation_output.argmax(dim=1) == y_batch.argmax(dim=1))
                    .sum()
                    .item()
                )
            else:
                total_correct += (
                    (perturbation_output.argmax(dim=1) == y_batch).sum().item()
                )
            if i % 100 == 0:
                print(
                    f"Batch {i+1}/{len(train_loader)}, Loss: {(loss.item() * grad_accumulation_steps):.4f}, Accuracy: {total_correct/total_size:.4f}"
                )
        # Scheduler step
        if e < 5:
            warmup.step()
        else:
            scheduler.step()

        print(
            f"Epoch {e+1}/{num_epochs}, Loss: {total_loss/len(train_loader):.4f}, "
            f"Accuracy: {total_correct/total_size:.4f}"
        )
        train_loss_arr.append(total_loss / len(train_loader))
        train_acc_arr.append(total_correct / total_size)
        # Validation/Test
        model.eval()
        correct = 0
        total = 0
        total_loss = 0
        with torch.no_grad():
            for X_batch, y_batch in test_loader:
                X_batch, y_batch = X_batch.to(device), y_batch.to(device)
                perturbation_output = model(X_batch)
                loss = criterion(perturbation_output, y_batch)
                total_loss += loss.item()
                total += y_batch.size(0)
                correct += (perturbation_output.argmax(dim=1) == y_batch).sum().item()

        accuracy = correct / total
        print(
            f"Epoch {e+1}/{num_epochs}, Loss (Test): {total_loss/len(test_loader):.4f}, "
            f"Accuracy (Test): {accuracy:.4f}"
        )
        test_loss_arr.append(total_loss / len(test_loader))
        test_acc_arr.append(accuracy)
        # plot
        import matplotlib.pyplot as plt

        plt.figure()
        plt.plot(train_loss_arr, label="train loss")
        plt.plot(test_loss_arr, label="test loss")
        plt.legend()
        plt.savefig(f"./plots/epoch_{e}_loss.png")
        plt.figure()
        plt.plot(train_acc_arr, label="train acc")
        plt.plot(test_acc_arr, label="test acc")
        plt.legend()
        plt.savefig(f"./plots/epoch_{e}_acc.png")


if __name__ == "__main__":
    main()
