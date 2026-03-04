import torch.nn as nn
import torch.nn.functional as F

class TowerMLP(nn.Module):
    def __init__(self, input_size=784, hidden_size=128, num_classes=15, depth=6):
        super(TowerMLP, self).__init__()
        layers = []
        layers.append(nn.Linear(input_size, hidden_size))
        for _ in range(depth - 2):
            layers.append(nn.Linear(hidden_size, hidden_size))
        layers.append(nn.Linear(hidden_size, num_classes))
        self.layers = nn.ModuleList(layers)

    def forward(self, x):
        for i, layer in enumerate(self.layers[:-1]):
            x = layer(x)
            x = F.relu(x)
        x = self.layers[-1](x)
        return x
