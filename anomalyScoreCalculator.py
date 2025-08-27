import os
import cv2
import numpy as np
import torch
from autoencoder import Autoencoder  # Your PyTorch model class

# Load trained PyTorch model
model = Autoencoder()
model.load_state_dict(torch.load("autoencoder.pth"))
model.eval()

# Folder with test video frames
test_folder = "frames/anomaly_01"
frame_files = sorted(os.listdir(test_folder))

scores = []

for file in frame_files:
    img_path = os.path.join(test_folder, file)
    frame = cv2.imread(img_path)
    frame = cv2.resize(frame, (128, 128))  # Match training size
    frame = frame.astype("float32") / 255.0
    frame = np.expand_dims(frame, axis=0)          # (1, 128, 128, 3)
    frame = np.transpose(frame, (0, 3, 1, 2))       # (1, 3, 128, 128)
    frame_tensor = torch.tensor(frame, dtype=torch.float32)

    with torch.no_grad():
        reconstructed = model(frame_tensor)

    mse = torch.mean((frame_tensor - reconstructed) ** 2).item()
    scores.append(mse)

print("Anomaly scores:", scores)
