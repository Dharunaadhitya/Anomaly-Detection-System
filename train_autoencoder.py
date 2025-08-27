import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from autoencoder import Autoencoder
import numpy as np

# Load normal features
X = np.load("features/normal_combined_features.npy")

# Convert to PyTorch tensor
X_tensor = torch.tensor(X, dtype=torch.float32)

# Prepare DataLoader
batch_size = 32
dataset = TensorDataset(X_tensor)
loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)

# Initialize model, loss, optimizer
model = Autoencoder()
criterion = nn.MSELoss()
optimizer = optim.Adam(model.parameters(), lr=1e-3)

# Train
epochs = 20
for epoch in range(epochs):
    total_loss = 0
    for batch in loader:
        x = batch[0]
        recon = model(x)
        loss = criterion(recon, x)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        total_loss += loss.item()

    avg_loss = total_loss / len(loader)
    print(f"Epoch {epoch+1}/{epochs}, Loss: {avg_loss:.6f}")

# Save trained model
torch.save(model.state_dict(), "autoencoder.pth")
