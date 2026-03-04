import numpy as np

train_data = np.load("quickdraw_train.npz")
test_data = np.load("quickdraw_test.npz")

print("Train keys:", train_data.files)
print("Test keys:", test_data.files)
