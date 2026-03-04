import torch
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix
from data_loader import load_quickdraw
from model_champion import ChampionMLP

# Load data (with validation split)
train_loader, val_loader, _ = load_quickdraw("quickdraw_train.npz", "quickdraw_test.npz")

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Load trained Champion model
model = ChampionMLP().to(device)
model.load_state_dict(torch.load("champion_model.pth", map_location=device))
model.eval()

# Collect predictions and true labels from validation set
all_preds = []
all_labels = []

with torch.no_grad():
    for x_batch, y_batch in val_loader:
        x_batch, y_batch = x_batch.to(device), y_batch.to(device)
        outputs = model(x_batch)
        _, predicted = torch.max(outputs.data, 1)
        all_preds.extend(predicted.cpu().numpy())
        all_labels.extend(y_batch.cpu().numpy())

# Compute confusion matrix
cm = confusion_matrix(all_labels, all_preds)

# Load class names from training file
train_data = np.load("quickdraw_train.npz")
class_names = train_data['class_names']

# Plot confusion matrix
plt.figure(figsize=(10,8))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=class_names, yticklabels=class_names)
plt.xlabel("Predicted")
plt.ylabel("True")
plt.title("Confusion Matrix - Champion Model")
plt.show()
