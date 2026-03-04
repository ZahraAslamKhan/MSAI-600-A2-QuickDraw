import torch
import torch.optim as optim
import torch.nn as nn
from data_loader import load_quickdraw
from model_pancake import PancakeMLP

train_loader, val_loader, test_tensor = load_quickdraw("quickdraw_train.npz", "quickdraw_test.npz")


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = PancakeMLP().to(device)

criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=0.001)

for epoch in range(20):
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
    print(f"Epoch {epoch+1}, Loss: {total_loss:.4f}, Accuracy: {100*correct/total:.2f}%")

torch.save(model.state_dict(), "pancake_model.pth")
