import torch.nn as nn
import torch.nn.functional as F

class PancakeMLP(nn.Module):
    def __init__(self, input_size=784, hidden_size=2048, num_classes=15):
        super(PancakeMLP, self).__init__()
        self.fc1 = nn.Linear(input_size, hidden_size)
        self.fc2 = nn.Linear(hidden_size, num_classes)

    def forward(self, x):
        x = self.fc1(x)
        x = F.relu(x)
        x = self.fc2(x)
        return x
