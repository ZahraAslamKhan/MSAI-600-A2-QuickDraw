import torch
import numpy as np
from model_champion import ChampionMLP
from data_loader import load_quickdraw

# Load data (no need for validation here, just test set)
_, _, test_tensor = load_quickdraw("quickdraw_train.npz", "quickdraw_test.npz")

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Load trained Champion model
model = ChampionMLP().to(device)
model.load_state_dict(torch.load("champion_model.pth", map_location=device))
model.eval()

# Generate predictions
predictions = []
with torch.no_grad():
    for x in test_tensor:
        x = x.to(device)
        output = model(x.unsqueeze(0))
        _, predicted = torch.max(output.data, 1)
        predictions.append(predicted.item())

# Save predictions as CSV-style file
np.savetxt("champion_predictions.csv", predictions, fmt="%d", delimiter=",")
print("Predictions saved to champion_predictions.csv")
