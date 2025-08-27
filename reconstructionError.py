import torch
from autoencoder import Autoencoder
# Assuming your Autoencoder class is defined as before and loaded
autoencoder = Autoencoder(input_dim=512)
autoencoder.load_state_dict(torch.load("autoencoder.pth"))
autoencoder.eval()


import torch.nn.functional as F
import numpy as np

test_features = np.load("features/featureAnomaly.npy")

# Convert features to torch tensor
test_tensor = torch.tensor(test_features, dtype=torch.float32)

# Store errors
reconstruction_errors = []

# Disable gradient tracking
with torch.no_grad():
    for i in range(test_tensor.shape[0]):
        input_vec = test_tensor[i].unsqueeze(0)  # Shape: [1, 512]
        output_vec = autoencoder(input_vec)      # Output: [1, 512]

        # MSE Loss between input and output
        error = F.mse_loss(output_vec, input_vec).item()
        reconstruction_errors.append(error)

# Convert to numpy array
reconstruction_errors = np.array(reconstruction_errors)

# Save anomaly scores (optional)
np.save("anomaly_scores.npy", reconstruction_errors)


print(reconstruction_errors.shape)   # e.g., (145,)
print(reconstruction_errors[:5])    # e.g., [0.0012, 0.0014, 0.1253, 0.0021, 0.0011]


import matplotlib.pyplot as plt

plt.figure(figsize=(12,4))
plt.plot(reconstruction_errors, label="Reconstruction Error")
plt.xlabel("Frame Index")
plt.ylabel("Anomaly Score")
plt.title("Anomaly Score per Frame")
plt.legend()
plt.grid(True)
plt.show()


# Set threshold (manually or dynamically)
# threshold = 0.01   # You can adjust this
threshold = np.mean(reconstruction_errors) + 0.5 * np.std(reconstruction_errors)
# Get indices of anomalies
anomaly_indices = np.where(reconstruction_errors > threshold)[0]

print("Anomalous frames:", anomaly_indices)
print("Total anomalies detected:", len(anomaly_indices))

print("Mean error:", np.mean(reconstruction_errors))
print("Std error:", np.std(reconstruction_errors))
print("Threshold:", threshold)

