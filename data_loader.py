import numpy as np
import torch
from torch.utils.data import TensorDataset, DataLoader, random_split

def load_quickdraw(train_path, test_path, batch_size=128, val_split=0.2):
    train_data = np.load(train_path)
    test_data = np.load(test_path)

    x_train = train_data['x_train'].astype(np.float32) / 255.0
    y_train = train_data['y_train'].astype(np.int64)
    x_test = test_data['test_images'].astype(np.float32) / 255.0

    x_train = x_train.reshape(-1, 784)
    x_test = x_test.reshape(-1, 784)

    dataset = TensorDataset(torch.tensor(x_train), torch.tensor(y_train))
    val_size = int(len(dataset) * val_split)
    train_size = len(dataset) - val_size
    train_dataset, val_dataset = random_split(dataset, [train_size, val_size])

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)

    return train_loader, val_loader, torch.tensor(x_test)
