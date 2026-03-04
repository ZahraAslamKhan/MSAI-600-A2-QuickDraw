import torch
import torch.optim as optim
import torch.nn as nn
from data_loader import load_quickdraw
from model_champion import ChampionMLP
from utils import evaluate, plot_curves

train_loader, val_loader, test_tensor = load_quickdraw("quickdraw_train.npz", "quickdraw_test.npz")

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = ChampionMLP().to(device)

criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=0.0008, weight_decay=1e-5)

train_acc, val_acc, train_loss, val_loss = [], [], [], []

for epoch in range(25):  # balanced training budget
    model.train()
    total_loss = 0
    correct = 0
    total = 0
    for x_batch, y_batch in train_loader:
        x_batch, y_batch = x_batch.to(device), y_batch.to(device)
        optimizer.zero_grad()
        outputs = model(x_batch)
        loss = criterion(outputs, y_batch)
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
        _, predicted = torch.max(outputs.data, 1)
        correct += (predicted == y_batch).sum().item()
        total += y_batch.size(0)

    train_loss.append(total_loss / len(train_loader))
    train_acc.append(100 * correct / total)

    val_l, val_a = evaluate(model, val_loader, device, criterion)
    val_loss.append(val_l)
    val_acc.append(val_a)

    print(f"Epoch {epoch+1}, Train Acc: {train_acc[-1]:.2f}%, Val Acc: {val_acc[-1]:.2f}%")

torch.save(model.state_dict(), "champion_model.pth")
plot_curves(train_acc, val_acc, train_loss, val_loss)
