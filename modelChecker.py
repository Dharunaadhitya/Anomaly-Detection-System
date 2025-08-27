import torch
from autoencoder import Autoencoder

# Create model architecture
model = Autoencoder()
model.load_state_dict(torch.load("autoencoder.pth"))

print("✅ Model loaded successfully.")

dummy_input = torch.randn(1, 512)  # 1 feature vector of shape (512,)
output = model(dummy_input)

print("Input shape :", dummy_input.shape)
print("Output shape:", output.shape)
