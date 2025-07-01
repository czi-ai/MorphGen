from dataset import CellDataModule


def setup_data(cfg):
    datamodule = CellDataModule(cfg)
    train_dataloader = datamodule.get_train_loader()
    return datamodule, train_dataloader
